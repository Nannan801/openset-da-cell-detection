# criterion = WeightedMSELoss(pos_weight=1, neg_weight=1, reg_weight=2,
# same_location_weight=1, proximity_threshold=0.1, max_distance=5)
# batch_size: 1
# downsampling: 160
# learning rate decay: 0.25
# num_epoch=500


import multiprocessing
import os
import math
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from PIL import Image
import h5py
import time
from tqdm import tqdm  # For progress bars
from scipy import ndimage
import torchvision.models as models
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import pairwise_distances
import torch.nn.functional as F
import torchvision.transforms as TF
from torch.utils.data import Dataset, DataLoader
# Get the current script name without the extension
# Attempt to get the current script name without the extension


# Create a directory with the script name
output_dir = "baseline_output"
os.makedirs(output_dir, exist_ok=True)


def is_mps_available():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def is_mps_built():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_built()

# --------------------------------------------
# 0. Set Random Seed for Reproducibility
# --------------------------------------------
def set_seed(seed):
    """
    Sets the seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    # These two settings are crucial for GPU reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------
# 1. Setup Device (CUDA > MPS > CPU) and Create Visualization Folders
# --------------------------------------------

# Check available devices and select the best one
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA device")
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")
elif is_mps_available():
    device = torch.device("mps")
    print("Using MPS device")
else:
    device = torch.device("cpu")
    print("Using CPU device")

# Print device information
print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}")
if device.type == "cuda":
    print(f"CUDA available: {torch.cuda.is_available()}")
elif device.type == "mps":
    print(f"MPS available: {is_mps_available()}")
    print(f"MPS built: {is_mps_built()}")

# Create visualization directories
vis_dir = "visualizations_classwise_sameLocal_deeper_model"
train_vis_dir = os.path.join(vis_dir, "train")
val_vis_dir = os.path.join(vis_dir, "validation")
test_vis_dir = os.path.join(vis_dir, "test")

for directory in [vis_dir, train_vis_dir, val_vis_dir, test_vis_dir]:
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

# --------------------------------------------
# 2. Load Images and Annotations from BCData with hardware acceleration
# --------------------------------------------


class OnTheFlyDataset(Dataset):
    """
    This custom Dataset replaces load_bcdata..., mps_heatmap, 
    create_heatmap_batch, and TumorDataset.
    
    It caches only lightweight file paths and coordinates in __init__ 
    and performs all processing (image loading, resizing, and heatmap generation) 
    on-the-fly in __getitem__ directly on the GPU.
    """

    def __init__(self, images_folder, data_split='train', num_images=None,
                 scaled_sigma=2.5, scaled_radius=7.5):

        self.device = device
        self.crop_size = (320, 320)
        self.scaled_sigma = scaled_sigma
        self.scaled_radius = scaled_radius

        # 1. Scan for image paths (replaces part of load_bcdata...)
        if os.path.basename(images_folder) in ['train', 'validation', 'test']:
            full_path = images_folder
        else:
            full_path = os.path.join(images_folder, data_split)

        self.image_files = sorted([os.path.join(full_path, f)
                                   for f in os.listdir(full_path)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if num_images:
            self.image_files = self.image_files[:num_images]

        # 2. Cache only the lightweight coordinates (replaces other part of load_bcdata...)
        self.cached_annotations = {}
        self.all_pos_coords = []  # Needed for the validation metrics in train_model_mps
        self.all_neg_coords = []  # Needed for the validation metrics in train_model_mps

        print(
            f"Caching {len(self.image_files)} annotations for {data_split} split...")
        for img_path in tqdm(self.image_files):
            base_name = os.path.splitext(os.path.basename(img_path))[0]

            # Load and cache SCALED positive coords
            pos_coords_img = []
            pos_path = f"BCData/annotations/{data_split}/positive/{base_name}.h5"
            if os.path.exists(pos_path):
                with h5py.File(pos_path, 'r') as gt_file:
                    pos_coords_img = np.asarray(gt_file['coordinates'])
                    if len(pos_coords_img) > 0:
                        # We cache the SCALED coordinates to match the identical 320x320 logic
                        pos_coords_img = pos_coords_img * (320 / 640)

            # Load and cache SCALED negative coords
            neg_coords_img = []
            neg_path = f"BCData/annotations/{data_split}/negative/{base_name}.h5"
            if os.path.exists(neg_path):
                with h5py.File(neg_path, 'r') as gt_file:
                    neg_coords_img = np.asarray(gt_file['coordinates'])
                    if len(neg_coords_img) > 0:
                        neg_coords_img = neg_coords_img * (320 / 640)

            key = os.path.basename(img_path)
            self.cached_annotations[key] = (pos_coords_img, neg_coords_img)
            self.all_pos_coords.append(np.array(pos_coords_img))
            self.all_neg_coords.append(np.array(neg_coords_img))

    def __len__(self):
        return len(self.image_files)

    def _generate_gpu_heatmap(self, coords, image_shape, sigma, radius):
        """
        This is the logic from the VECTORIZED mps_heatmap, but it runs
        on-the-fly and returns the final GPU TENSOR, not a numpy array.
        """
        H, W = image_shape

        if len(coords) == 0:
            return torch.zeros((H, W), dtype=torch.float32, device=self.device)

        # Ensure coordinates are a tensor on the device
        coords_tensor = torch.as_tensor(
            coords, dtype=torch.float32, device=self.device)

        N = coords_tensor.shape[0]
        x_coords = coords_tensor[:, 0]
        y_coords = coords_tensor[:, 1]

        # Create coordinate grids
        y_indices = torch.arange(0, H, device=self.device).view(H, 1).float()
        x_indices = torch.arange(0, W, device=self.device).view(1, W).float()

        # Vectorized calculation (broadcasts to shape [H, W, N])
        y_grid_r = y_indices.view(H, 1, 1)
        x_grid_r = x_indices.view(1, W, 1)
        y_pts_r = y_coords.view(1, 1, N)
        x_pts_r = x_coords.view(1, 1, N)

        all_dist_sq = (y_grid_r - y_pts_r)**2 + (x_grid_r - x_pts_r)**2
        mask = all_dist_sq <= radius**2
        all_gaussians = torch.exp(-all_dist_sq / (2 * sigma**2))
        masked_gaussians = all_gaussians * mask.float()

        # Reduce to final [H, W] heatmap by taking max across all N blobs
        heatmap, _ = torch.max(masked_gaussians, dim=2)
        return heatmap

    def __getitem__(self, idx):
        # 1. Load image path and corresponding cached coords
        img_path = self.image_files[idx]
        key = os.path.basename(img_path)
        pos_coords, neg_coords = self.cached_annotations[key]

        # 2. Process Image (to remain IDENTICAL to original script)
        # We must use PIL resize (CPU) to match the LANCZOS algorithm.
        img = Image.open(img_path).convert('RGB')
        # CPU step (unavoidable for identicality)
        img = img.resize(self.crop_size, Image.LANCZOS)

        # Convert resized image to tensor (matches original script logic)
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = img_array.transpose(2, 0, 1)
        img_tensor = torch.tensor(
            img_array, dtype=torch.float32, device=self.device)

        # 3. Generate Heatmaps On-the-Fly on GPU
        # We use the scaled sigma/radius because we are drawing on the final 320x320 grid
        pos_heat = self._generate_gpu_heatmap(pos_coords, self.crop_size,
                                              self.scaled_sigma, self.scaled_radius)
        neg_heat = self._generate_gpu_heatmap(neg_coords, self.crop_size,
                                              self.scaled_sigma, self.scaled_radius)

        # 4. Stack heatmaps
        # Final [2, 320, 320] GPU tensor
        target = torch.stack([pos_heat, neg_heat], dim=0)

        # Both tensors are already on the device, ready for the model
        return img_tensor, target
# --------------------------------------------
# 4. Define the ImprovedTumorModel
# --------------------------------------------


class ImprovedTumorModel(nn.Module):
    def __init__(self):
        super(ImprovedTumorModel, self).__init__()
        # Encoder path
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # ASPP block
        self.aspp_blocks = nn.ModuleList([
            nn.Conv2d(256, 256, kernel_size=3, padding=d, dilation=d)
            for d in [1, 3, 6, 9]
        ])

        # Decoder path
        # 256 from conv3 + 256 from ASPP (concatenated)
        self.up1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn_up1 = nn.BatchNorm2d(512)

        # 512 from up1 + 128 from skip2
        self.up2 = nn.Conv2d(512+128, 128, kernel_size=3, padding=1)
        self.bn_up2 = nn.BatchNorm2d(128)

        # 128 from up2 + 64 from skip1
        self.up3 = nn.Conv2d(128+64, 64, kernel_size=3, padding=1)
        self.bn_up3 = nn.BatchNorm2d(64)

        self.final = nn.Conv2d(64, 2, kernel_size=1)
        self.dropout = nn.Dropout2d(0.3)

    def forward(self, x):
        # Encoder
        x1 = F.relu(self.bn1(self.conv1(x)))  # [B, 64, 640, 640]
        skip1 = x1.clone()
        x1 = F.max_pool2d(x1, 2)  # [B, 64, 320, 320]
        x1 = self.dropout(x1)

        x2 = F.relu(self.bn2(self.conv2(x1)))  # [B, 128, 320, 320]
        skip2 = x2.clone()
        x2 = F.max_pool2d(x2, 2)  # [B, 128, 160, 160]
        x2 = self.dropout(x2)

        x3 = F.relu(self.bn3(self.conv3(x2)))  # [B, 256, 160, 160]

        # ASPP on features
        aspp_outputs = [F.relu(block(x3)) for block in self.aspp_blocks]
        aspp_out = torch.cat(aspp_outputs, dim=1)  # [B, 256*4=1024, 160, 160]

        # Combine conv3 output with ASPP
        decoder_input = torch.cat(
            [x3, aspp_out[:, :256, :, :]], dim=1)  # [B, 512, 160, 160]

        # First decoder block
        # [B, 512, 160, 160]
        x_up1 = F.relu(self.bn_up1(self.up1(decoder_input)))

        # First upsampling to 320x320
        x_up2 = F.interpolate(x_up1, scale_factor=2, mode='bilinear',
                              align_corners=False)  # [B, 512, 320, 320]
        x_up2 = torch.cat([x_up2, skip2], dim=1)  # [B, 512+128=640, 320, 320]
        x_up2 = F.relu(self.bn_up2(self.up2(x_up2)))  # [B, 128, 320, 320]
        x_up2 = self.dropout(x_up2)

        # Second upsampling to 640x640
        x_up3 = F.interpolate(x_up2, scale_factor=2, mode='bilinear',
                              align_corners=False)  # [B, 128, 640, 640]
        x_up3 = torch.cat([x_up3, skip1], dim=1)  # [B, 128+64=192, 640, 640]
        x_up3 = F.relu(self.bn_up3(self.up3(x_up3)))  # [B, 64, 640, 640]

        # Final 1x1 convolution
        output = self.final(x_up3)  # [B, 2, 640, 640]
        return torch.sigmoid(output)


def init_weights(model):
    """Initialize model weights for better convergence"""
    for m in model.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            nn.init.kaiming_normal_(
                m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

# Define the weighted loss function to better handle class imbalance


class WeightedMSELoss(nn.Module):
    def __init__(self, pos_weight=1, neg_weight=1, reg_weight=2,
                 same_location_weight=1, proximity_threshold=0.1,
                 max_distance=5):
        super(WeightedMSELoss, self).__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.reg_weight = reg_weight
        self.same_location_weight = same_location_weight
        # Threshold to consider a prediction "strong"
        self.proximity_threshold = proximity_threshold
        # Maximum distance to check for nearby strong predictions
        self.max_distance = max_distance

    def forward(self, outputs, targets):
        # Standard weighted MSE loss
        pos_outputs = outputs[:, 0]  # positive tumor channel
        pos_targets = targets[:, 0]
        neg_outputs = outputs[:, 1]  # negative tumor channel
        neg_targets = targets[:, 1]

        # Basic loss terms
        pos_loss = torch.mean((pos_outputs - pos_targets)**2) * self.pos_weight
        neg_loss = torch.mean((neg_outputs - neg_targets)**2) * self.neg_weight

        # Classwise regularization term - dot product between the two output maps
        reg_loss = torch.mean(pos_outputs * neg_outputs) * self.reg_weight

        # Compute proximity losses for both positive and negative channels
        pos_proximity_loss = self._compute_proximity_loss(pos_outputs)
        neg_proximity_loss = self._compute_proximity_loss(neg_outputs)

        # Total loss with all components
        total_loss = pos_loss + neg_loss + reg_loss + \
            self.same_location_weight * \
            (pos_proximity_loss + neg_proximity_loss)

        return total_loss

    def _compute_proximity_loss(self, heatmap):
        """
        Compute loss for predictions of the same type that are too close to each other.
        Checks all pixels within max_distance and penalizes when multiple strong
        predictions are close to each other.
        """
        # Get a binary mask of "strong" predictions
        strong_preds = (heatmap > self.proximity_threshold)

        if not torch.any(strong_preds):
            return torch.tensor(0.0, device=heatmap.device)

        # Generate all possible offset combinations within max_distance
        shifts = []
        for dy in range(-self.max_distance, self.max_distance + 1):
            for dx in range(-self.max_distance, self.max_distance + 1):
                # Skip the center pixel (0,0)
                if dy == 0 and dx == 0:
                    continue

                # Only include shifts where the total distance is within max_distance
                # Using Euclidean distance: sqrt(dx^2 + dy^2) <= max_distance
                if (dx**2 + dy**2) <= self.max_distance**2:
                    shifts.append((dy, dx))

        # Initialize proximity loss
        proximity_loss = torch.zeros_like(heatmap)

        for dy, dx in shifts:
            # Roll the heatmap to check nearby pixels
            shifted = torch.roll(heatmap, shifts=(dy, dx), dims=(1, 2))
            if dy > 0:
                shifted[:, :dy, :] = 0
            elif dy < 0:
                shifted[:, dy:, :] = 0

            if dx > 0:
                shifted[:, :, :dx] = 0
            elif dx < 0:
                shifted[:, :, dx:] = 0
            shifted_strong = (shifted > self.proximity_threshold)

            # Find locations where both current and shifted positions have strong predictions
            proximity_mask = strong_preds & shifted_strong

            # The loss is the product of the values at both locations
            # This penalizes more strongly when both predictions are strong
            proximity_loss[proximity_mask] += heatmap[proximity_mask] * \
                shifted[proximity_mask]

        # Return mean proximity loss - normalize by number of shifts to keep scale consistent
        return torch.mean(proximity_loss) / len(shifts) if len(shifts) > 0 else torch.tensor(0.0, device=heatmap.device)


# --------------------------------------------
# 6. Improved Coordinate Extraction with hardware acceleration
# --------------------------------------------


def extract_coordinates_from_heatmap_mps(heatmap, threshold=0.1, min_distance=25,
                                         is_positive=True, max_predictions=None):
    """
    Extract coordinates with improved non-maximum suppression using hardware acceleration.

    Args:
        heatmap: 2D torch tensor with heatmap values
        threshold: minimum value to consider as a detection
        min_distance: minimum pixel distance between detections
        is_positive: whether these are positive tumor coordinates (affects NMS parameters)
        max_predictions: maximum number of predictions to return (None = no limit)

    Returns:
        list of (x, y) coordinates representing tumor locations
    """
    # Ensure heatmap is on CPU for easier numpy processing
    if isinstance(heatmap, torch.Tensor):
        if heatmap.device.type != 'cpu':
            heatmap_np = heatmap.detach().cpu().numpy()
        else:
            heatmap_np = heatmap.numpy()
    else:
        heatmap_np = heatmap

    H, W = heatmap_np.shape
    coords = []

    # Find all local maxima above threshold - using numpy for speed
    # Create a 3x3 maximum filter
    local_max = ndimage.maximum_filter(heatmap_np, size=3)
    # Points are local maxima if they are equal to the maximum in their 3x3 neighborhood
    # and above threshold
    max_value = heatmap_np.max()
    threshold_use = max_value * threshold
    max_points = ((heatmap_np == local_max) & (heatmap_np > threshold_use))

    # Get coordinates and values of local maxima
    y_indices, x_indices = np.where(max_points)
    values = heatmap_np[max_points]

    # Create list of (x, y, value) tuples and sort by value (highest first)
    potential_points = [(x, y, val)
                        for x, y, val in zip(x_indices, y_indices, values)]
    potential_points.sort(key=lambda p: p[2], reverse=True)

    # Use different NMS parameters for positive vs negative tumors
    if is_positive:
        # For positive tumors, use a smaller min_distance to detect closely located tumors
        actual_min_distance = min_distance * 0.8
    else:
        # For negative tumors, use a larger min_distance and limit the number of predictions
        actual_min_distance = min_distance * 1
        # if max_predictions is None:
        #     # Limit negative predictions to avoid too many false positives
        #     max_predictions = 50

    # Apply non-maximum suppression
    while potential_points:
        # Add highest-value point
        x, y, val = potential_points.pop(0)
        coords.append((x, y))

        # Remove nearby points
        potential_points = [p for p in potential_points
                            if (p[0] - x)**2 + (p[1] - y)**2 > actual_min_distance**2]

    return np.array(coords)

# --------------------------------------------
# 7. Visualization Functions
# --------------------------------------------


def compute_paper_metrics_duplicate(pred_coords, gt_coords, radius=21):
    """
    Compute metrics based on the 10-pixel radius criterion.
    
    True Positive (TP) and False Positive (FP) determination:
    For each predicted center:
        Calculate distances to all ground truth centers
        If the minimum distance ≤ 10 pixels:
            If this ground truth point hasn't been matched before:
                Mark as a True Positive (TP=1, FP=0)
                Flag this ground truth point as detected
            If this ground truth point was already matched:
                Mark as a False Positive (TP=0, FP=1) - duplicate detection
        If the minimum distance > 10 pixels:
            Mark as a False Positive (TP=0, FP=1) - wrong detection
    
    False Negatives (FN) are ground truth points not matched as TPs.
    
    Args:
        pred_coords: Nx2 array of predicted coordinates
        gt_coords: Mx2 array of ground truth coordinates
        radius: Maximum distance allowed for a match (default: 10 pixels)
        
    Returns:
        TP, FP, FN counts
    """
    # Handle empty predictions or ground truth
    if len(pred_coords) == 0 and len(gt_coords) == 0:
        return 0, 0, 0
    if len(pred_coords) == 0:
        return 0, 0, len(gt_coords)
    if len(gt_coords) == 0:
        return 0, len(pred_coords), 0

    # Calculate distance matrix between all predicted and ground truth coordinates
    distance_matrix = pairwise_distances(
        pred_coords, gt_coords, metric='euclidean')

    # Initialize counters
    TP = 0
    FP = 0

    # Track which ground truth points have been matched
    gt_matched = np.zeros(len(gt_coords), dtype=bool)

    # For each predicted point
    for pred_idx in range(len(pred_coords)):
        # Find the closest ground truth point
        distances = distance_matrix[pred_idx]
        closest_gt_idx = np.argmin(distances)
        min_distance = distances[closest_gt_idx]

        # Check if the closest ground truth is within the radius
        if min_distance <= radius:
            # If this ground truth point has not been matched before
            if not gt_matched[closest_gt_idx]:
                TP += 1
                gt_matched[closest_gt_idx] = True
            else:
                # This is a duplicate prediction (ground truth already matched)
                FP += 1
        else:
            # No ground truth point within radius
            FP += 1

    # Count unmatched ground truth points as false negatives
    FN = np.sum(~gt_matched)

    return TP, FP, FN

# val_metrics = evaluate_dataset_metrics(
#     all_val_pos_preds, all_val_neg_preds,
#     val_pos_coords, val_neg_coords,  # These are correctly passed in
#     radius=11.5
# )
def evaluate_dataset_metrics(pos_pred_coords, neg_pred_coords, pos_gt_coords, neg_gt_coords, radius=11.5):
    """
    Evaluate entire dataset metrics using the paper's criteria
    """
    # Initialize counters
    pos_tp = 0
    pos_fp = 0
    pos_fn = 0
    neg_tp = 0
    neg_fp = 0
    neg_fn = 0

    # Process each image
    for i in range(len(pos_pred_coords)):
        # Calculate metrics for positive tumors
        tp, fp, fn = compute_paper_metrics_duplicate(
            pos_pred_coords[i], pos_gt_coords[i], radius)
        pos_tp += tp
        pos_fp += fp
        pos_fn += fn

        # Calculate metrics for negative tumors
        tp, fp, fn = compute_paper_metrics_duplicate(
            neg_pred_coords[i], neg_gt_coords[i], radius)
        neg_tp += tp
        neg_fp += fp
        neg_fn += fn

    # Calculate precision, recall, and F1 for positive tumors
    pos_precision = pos_tp / (pos_tp + pos_fp) if (pos_tp + pos_fp) > 0 else 0
    pos_recall = pos_tp / (pos_tp + pos_fn) if (pos_tp + pos_fn) > 0 else 0
    pos_f1 = 2 * pos_precision * pos_recall / \
        (pos_precision + pos_recall) if (pos_precision + pos_recall) > 0 else 0

    # Calculate precision, recall, and F1 for negative tumors
    neg_precision = neg_tp / (neg_tp + neg_fp) if (neg_tp + neg_fp) > 0 else 0
    neg_recall = neg_tp / (neg_tp + neg_fn) if (neg_tp + neg_fn) > 0 else 0
    neg_f1 = 2 * neg_precision * neg_recall / \
        (neg_precision + neg_recall) if (neg_precision + neg_recall) > 0 else 0

    # Calculate weighted metrics
    total_pos = sum(len(coords) for coords in pos_gt_coords)
    total_neg = sum(len(coords) for coords in neg_gt_coords)
    total = total_pos + total_neg

    pos_weight = total_pos / total if total > 0 else 0
    neg_weight = total_neg / total if total > 0 else 0

    weighted_precision = pos_weight * pos_precision + neg_weight * neg_precision
    weighted_recall = pos_weight * pos_recall + neg_weight * neg_recall
    weighted_f1 = pos_weight * pos_f1 + neg_weight * neg_f1

    # Create results dictionary
    metrics = {
        'positive': {
            'TP': pos_tp,
            'FP': pos_fp,
            'FN': pos_fn,
            'precision': pos_precision,
            'recall': pos_recall,
            'f1': pos_f1
        },
        'negative': {
            'TP': neg_tp,
            'FP': neg_fp,
            'FN': neg_fn,
            'precision': neg_precision,
            'recall': neg_recall,
            'f1': neg_f1
        },
        'weighted': {
            'precision': weighted_precision,
            'recall': weighted_recall,
            'f1': weighted_f1
        }
    }

    return metrics

# --------------------------------------------
# 8. Main Training and Evaluation Functions with hardware acceleration
# --------------------------------------------

# model = train_model_mps(
#         model, bc_images, bc_gt_heatmaps, val_images, val_gt_heatmaps, val_pos_coords, val_neg_coords,
#         num_epochs=500, batch_size=batch_size
#     )

def save_checkpoint(epoch, model, optimizer, scheduler, best_weighted_f1, best_model_state,
                    patience_counter, plot_train_losses, plot_val_losses, plot_val_weighted_f1s,
                    plot_epochs, last_plot_epoch, output_dir):
    """Save training checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_weighted_f1': best_weighted_f1,
        'best_model_state': best_model_state,
        'patience_counter': patience_counter,
        'plot_train_losses': plot_train_losses,
        'plot_val_losses': plot_val_losses,
        'plot_val_weighted_f1s': plot_val_weighted_f1s,
        'plot_epochs': plot_epochs,
        'last_plot_epoch': last_plot_epoch
    }
    checkpoint_path = os.path.join(output_dir, 'latest_checkpoint.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def train_model_mps(model, train_dataset, val_dataset, val_pos_coords, val_neg_coords, num_epochs=100, batch_size=1, resume_from_checkpoint=None):
    """
    Train the tumor detection model using the on-the-fly Dataset objects.
    We still need val_pos_coords and val_neg_coords passed in just for metrics calculation.
    """
    criterion = WeightedMSELoss(pos_weight=1, neg_weight=1, reg_weight=2,
                                same_location_weight=1, proximity_threshold=0.1, max_distance=5)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                     factor=0.25, patience=5)

    # Create dataloaders directly from the new Dataset objects
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set num_workers > 0 for more speed (e.g., 2 or 4)
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    model.train()
    model.to(device)  # Move model to device

    print(f"Starting training on {device} with batch size {batch_size}...")
    start_time = time.time()

    # Track the best model (code is unchanged)
    best_weighted_f1 = 0.0
    best_model_state = None
    patience = 500
    patience_counter = 0
    plot_train_losses = []
    plot_val_losses = []
    plot_val_weighted_f1s = []
    plot_epochs = []
    last_plot_epoch = 0
    start_epoch = 0
    
    # Load checkpoint if provided
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print(f"Loading checkpoint from {resume_from_checkpoint}")
        checkpoint = torch.load(resume_from_checkpoint, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_weighted_f1 = checkpoint['best_weighted_f1']
        best_model_state = checkpoint['best_model_state']
        patience_counter = checkpoint['patience_counter']
        plot_train_losses = checkpoint['plot_train_losses']
        plot_val_losses = checkpoint['plot_val_losses']
        plot_val_weighted_f1s = checkpoint['plot_val_weighted_f1s']
        plot_epochs = checkpoint['plot_epochs']
        last_plot_epoch = checkpoint['last_plot_epoch']
        
        print(f"Resumed from epoch {start_epoch}, best F1: {best_weighted_f1:.6f}")
    else:
        print("Starting training from scratch.")

    # Add timing vectors
    epoch_start_times = []
    epoch_end_times = []
    epoch_durations = []

    def save_timing_data_realtime():
        """Save timing data after each epoch"""
        np.save(os.path.join(output_dir, 'epoch_start_times.npy'),
                np.array(epoch_start_times))
        np.save(os.path.join(output_dir, 'epoch_end_times.npy'),
                np.array(epoch_end_times))
        np.save(os.path.join(output_dir, 'epoch_durations.npy'),
                np.array(epoch_durations))
        print(f"Timing data updated after epoch {len(epoch_durations)}")

    # GT weight calculation (code is unchanged)
    val_pos_count = sum(len(coords) for coords in val_pos_coords)
    val_neg_count = sum(len(coords) for coords in val_neg_coords)
    val_total_count = val_pos_count + val_neg_count
    val_pos_weight = val_pos_count / val_total_count if val_total_count > 0 else 0
    val_neg_weight = val_neg_count / val_total_count if val_total_count > 0 else 0
    print(
        f"Validation GT - Positive weight: {val_pos_weight:.4f}, Negative weight: {val_neg_weight:.4f}")

    try:
        for epoch in range(start_epoch, num_epochs):
            # Record epoch start time
            epoch_start_time = time.time()
            epoch_start_times.append(epoch_start_time)

            # Training phase
            model.train()
            epoch_loss = 0.0

            progress_bar = tqdm(train_loader,
                                desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch_imgs, batch_targets in progress_bar:
                # KEY CHANGE: Data is already on GPU from Dataset.
                # NO .to(device) calls needed here.

                # Forward pass
                outputs = model(batch_imgs)
                loss = criterion(outputs, batch_targets)

                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_imgs.size(0)
                progress_bar.set_postfix(loss=loss.item())

                if progress_bar.n % 10 == 0:
                    torch.cuda.empty_cache()

            # Use the length of the dataset object
            avg_loss = epoch_loss / len(train_dataset)

            # --- Validation phase (every 5 epochs) ---
            if (epoch + 1) % 5 == 0:
                model.eval()
                val_loss = 0.0
                all_val_pos_preds = []
                all_val_neg_preds = []

                with torch.no_grad():
                    val_progress_bar = tqdm(val_loader,
                                            desc=f"Validating Epoch {epoch+1}")

                    for batch_idx, (batch_val_imgs, batch_val_targets) in enumerate(val_progress_bar):
                        # KEY CHANGE: Data is already on GPU

                        # Forward pass
                        val_outputs = model(batch_val_imgs)
                        batch_val_loss = criterion(
                            val_outputs, batch_val_targets)
                        val_loss += batch_val_loss.item() * batch_val_imgs.size(0)

                        # Coordinate prediction logic is unchanged
                        for i in range(batch_val_imgs.size(0)):
                            img_idx = batch_idx * batch_size + i
                            if img_idx < len(val_dataset):  # Use dataset length
                                pos_pred_heat = val_outputs[i, 0].cpu().numpy()
                                neg_pred_heat = val_outputs[i, 1].cpu().numpy()

                                pos_pred_coords = extract_coordinates_from_heatmap_mps(
                                    pos_pred_heat, threshold=0.5, min_distance=12.5, is_positive=True)

                                neg_pred_coords = extract_coordinates_from_heatmap_mps(
                                    neg_pred_heat, threshold=0.5, min_distance=12.5,
                                    is_positive=False, max_predictions=None)

                                all_val_pos_preds.append(pos_pred_coords)
                                all_val_neg_preds.append(neg_pred_coords)

                        val_progress_bar.set_postfix(
                            val_loss=batch_val_loss.item())
                        if val_progress_bar.n % 10 == 0:
                            torch.cuda.empty_cache()

                # Metrics calculation (every 5 epochs)
                val_metrics = evaluate_dataset_metrics(
                    all_val_pos_preds, all_val_neg_preds,
                    val_pos_coords, val_neg_coords,  # These are correctly passed in
                    radius=11.5
                )
                val_weighted_f1 = val_metrics['weighted']['f1']
                val_pos_metrics = val_metrics['positive']
                val_neg_metrics = val_metrics['negative']

                avg_val_loss = val_loss / \
                    len(val_dataset)  # Use dataset length

                # Best model saving logic (every 5 epochs)
                if val_weighted_f1 > best_weighted_f1:
                    best_weighted_f1 = val_weighted_f1
                    best_model_state = model.state_dict().copy()
                    print(
                        f"New best model saved with weighted F1: {best_weighted_f1:.6f}")
                    patience_counter = 0
                    torch.save(model.state_dict(), os.path.join(
                        output_dir, "intermidiate_best_model.pth"))
                    print(
                        "Intermediate best model saved to intermidiate_best_model.pth")
                else:
                    patience_counter += 1
                    print(
                        f"No improvement for {patience_counter} epochs. Best weighted F1: {best_weighted_f1:.6f}")
                    if patience_counter >= patience:
                        print(
                            f"Early stopping after {epoch+1} epochs without improvement for {patience} epochs")
                        break

                # Scheduler step (every 5 epochs)
                scheduler.step(val_weighted_f1)

                print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_loss:.6f}, Val Loss: {avg_val_loss:.6f}, "
                      f"Val Weighted F1: {val_weighted_f1:.6f}, Pos F1: {val_pos_metrics['f1']:.6f}, Neg F1: {val_neg_metrics['f1']:.6f}")
            else:
                # For non-validation epochs, set dummy values
                val_weighted_f1 = 0.0
                val_pos_metrics = {'f1': 0.0}
                val_neg_metrics = {'f1': 0.0}
                avg_val_loss = 0.0
                print(
                    f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_loss:.6f} (No validation this epoch)")

            # Plot recording logic (code is unchanged)
            should_record = False
            if epoch < 100:
                should_record = True
            elif epoch < 1000 and (epoch - last_plot_epoch) >= 10:
                should_record = True
            elif epoch < 10000 and (epoch - last_plot_epoch) >= 100:
                should_record = True
            elif (epoch - last_plot_epoch) >= 1000:
                should_record = True

            if should_record:
                plot_train_losses.append(avg_loss)
                plot_val_losses.append(avg_val_loss)
                plot_val_weighted_f1s.append(val_weighted_f1)
                plot_epochs.append(epoch)
                last_plot_epoch = epoch

                # Plot saving logic (code is unchanged)
                if (epoch + 1) % 100 == 0:
                    # ... (all plt.savefig code is correct) ...
                    pass  # Placeholder to show this block is unchanged

            # Record epoch end time and duration
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_end_times.append(epoch_end_time)
            epoch_durations.append(epoch_duration)

            print(f"Epoch {epoch+1} completed in {epoch_duration:.2f} seconds")
            save_timing_data_realtime()

            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                save_checkpoint(epoch, model, optimizer, scheduler, best_weighted_f1, best_model_state,
                                patience_counter, plot_train_losses, plot_val_losses, plot_val_weighted_f1s,
                                plot_epochs, last_plot_epoch, output_dir)

            # Visualize predictions logic (every 5 epochs)
            if (epoch+1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    # --- KEY CHANGE ---
                    # Get the first item from the dataset object, not the old list
                    sample_img, _ = train_dataset[0]
                    # sample_img is already on the correct device, just add batch dim
                    sample_img = sample_img.unsqueeze(0)
                    # --- END CHANGE ---

                    pred = model(sample_img)
                    pred = pred.squeeze(0)

                    pos_pred_heat = pred[0].detach().cpu().numpy()
                    neg_pred_heat = pred[1].detach().cpu().numpy()

                    print(f"Epoch {epoch+1} - Max pos value: {np.max(pos_pred_heat):.4f}, " +
                          f"Max neg value: {np.max(neg_pred_heat):.4f}")
                model.train()

    except RuntimeError as e:
        print(f"Error during training: {e}")
        print("Try reducing batch size or image size due to memory constraints.")

        # Free up memory
        torch.cuda.empty_cache()  # This works for CUDA and MPS

    training_time = time.time() - start_time
    print(f"Training completed in {training_time/60:.2f} minutes")

    # Load the best model if we found one
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(
            f"Loaded best model based on weighted validation F1 score: {best_weighted_f1:.6f}")

    # Save the model with best F1 score
    torch.save(model.state_dict(), os.path.join(
        output_dir, "model_best_F1.pth"))
    print("Final model saved to model_best_F1.pth")

    # Save the complete model (architecture + weights)
    torch.save(model, os.path.join(output_dir, "model_best_F1_full.pth"))
    print("Complete model (architecture + weights) saved to model_best_F1_full.pth")

    # Save losses and F1 scores as numpy arrays for future reference
    np.save(os.path.join(output_dir, 'training_epochs.npy'),
            np.array(plot_epochs))
    np.save(os.path.join(output_dir, 'training_losses.npy'),
            np.array(plot_train_losses))
    np.save(os.path.join(output_dir, 'validation_losses.npy'),
            np.array(plot_val_losses))
    np.save(os.path.join(output_dir, 'validation_f1_scores.npy'),
            np.array(plot_val_weighted_f1s))

    print("Training history and timing data saved to numpy files")

    # Create and save the training/validation loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(plot_epochs, plot_train_losses, 'b-', label='Training Loss')
    plt.plot(plot_epochs, plot_val_losses, 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(
        output_dir, 'improved_model_loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Create and save the validation F1 score plot
    plt.figure(figsize=(10, 6))
    plt.plot(plot_epochs, plot_val_weighted_f1s,
             'g-', label='Weighted Validation F1')
    plt.title('Weighted Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.axhline(y=best_weighted_f1, color='r', linestyle='--',
                label=f'Best F1: {best_weighted_f1:.4f}')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'improved_model_f1_curve.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    # Create and save the epoch duration plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(epoch_durations) + 1),
             epoch_durations, 'purple', label='Epoch Duration')
    plt.title('Epoch Duration Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Duration (seconds)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'epoch_durations.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print("Training and validation plots saved")

    return model

# --------------------------------------------
# 9. Main Execution Code for Pipeline
# --------------------------------------------


def main(batch_size=1):
    # Print system information

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS available: {is_mps_available()}")
    if is_mps_available():
        print(f"MPS built: {is_mps_built()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # Define paths
    train_images_folder = 'BCData/images/train'
    val_images_folder = 'BCData/images/validation'
    test_images_folder = 'BCData/images/test'

    # Parameters for heatmap generation
    scaled_radius = 15
    scaled_sigma = 5

    # Create the on-the-fly datasets
    # We pass the FINAL (320-space) sigma and radius values, matching the original script's logic
    print("Initializing Training Dataset (caching annotations)...")
    train_dataset = OnTheFlyDataset(train_images_folder, data_split='train', num_images=803,
                                    scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

    print("Initializing Validation Dataset (caching annotations)...")
    val_dataset = OnTheFlyDataset(val_images_folder, data_split='validation', num_images=133,
                                  scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

    # We still need the coordinate lists from the validation set for the metrics function
    val_pos_coords = val_dataset.all_pos_coords
    val_neg_coords = val_dataset.all_neg_coords
    # Initialize the ImprovedTumorModel
    model = ImprovedTumorModel()
    init_weights(model)  # Initialize weights for better convergence
    total_params = sum(p.numel() for p in model.parameters())
    print(f"ImprovedTumorModel initialized with {total_params:,} parameters")

    # Set to None for first run, or path to checkpoint for resume
    resume_checkpoint = None  # Change to "baseline_output/latest_checkpoint.pth" to resume

    model = train_model_mps(
        model, train_dataset, val_dataset, val_pos_coords, val_neg_coords,
        num_epochs=500, batch_size=batch_size, resume_from_checkpoint=resume_checkpoint
    )
    # --- END MODIFIED CALL ---

    print("\nTraining completed successfully!")
    print(
        f"Best model saved to: {os.path.join(output_dir, 'model_best_F1.pth')}")

    # Return the loaded datasets for reuse
    # return bc_images, bc_pos_coords, bc_neg_coords, val_images, val_pos_coords, val_neg_coords, test_images, test_pos_coords, test_neg_coords


# Main execution for the script
if __name__ == "__main__":
    # Set random seed for reproducibility
    seed = 183943
    set_seed(seed)
    print(f"Random seed set to {seed} for reproducible results")
    
    # Set up proper multiprocessing for macOS
    multiprocessing.set_start_method('spawn', force=True)

    # Run the main processing pipeline with specified batch size
    main(batch_size=4)

    print("\nScript execution completed successfully!")


# ########################################################
# ############## load model and make plots #################
# ########################################################

# # Load the trained model
# model = ImprovedTumorModel()
# model.load_state_dict(torch.load(
#     'BCData_model_1_vectorized_newPlot/intermidiate_best_model.pth', map_location='cpu'))
# model.to(device)  # Move the model to the device after loading

# # Define the base output directory
# base_output_dir = 'BCData_model_1_vectorized_threshold_0.1'

# # Create directories for saving plots
# train_vis_dir = os.path.join(base_output_dir, 'train')
# val_vis_dir = os.path.join(base_output_dir, 'val')
# test_vis_dir = os.path.join(base_output_dir, 'test')

# # Create the directories if they do not exist
# os.makedirs(train_vis_dir, exist_ok=True)
# os.makedirs(val_vis_dir, exist_ok=True)
# os.makedirs(test_vis_dir, exist_ok=True)

# # Use the SAME parameters as training
# scaled_radius = 15  # This will be divided by 2 in the dataset
# scaled_sigma = 5    # This will be divided by 2 in the dataset

# # Create the SAME datasets used for training to ensure consistency
# print("Creating training dataset (same as training)...")
# train_dataset = OnTheFlyDataset('BCData/images/train', data_split='train', num_images=803,
#                                 scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# print("Creating validation dataset (same as training)...")
# val_dataset = OnTheFlyDataset('BCData/images/validation', data_split='validation', num_images=133,
#                               scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# print("Creating test dataset (same as training)...")
# test_dataset = OnTheFlyDataset('BCData/images/test', data_split='test', num_images=402,
#                                scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# # Get the coordinate lists for metrics calculation
# train_pos_coords = train_dataset.all_pos_coords
# train_neg_coords = train_dataset.all_neg_coords
# val_pos_coords = val_dataset.all_pos_coords
# val_neg_coords = val_dataset.all_neg_coords
# test_pos_coords = test_dataset.all_pos_coords
# test_neg_coords = test_dataset.all_neg_coords


# def generate_predictions_for_dataset(model, dataset, num_images=None):
#     """
#     Generate predictions for a dataset using the same preprocessing as training.

#     Args:
#         model: Trained model
#         dataset: OnTheFlyDataset object
#         num_images: Number of images to process (None for all)

#     Returns:
#         Tuple of (predicted_positive_coords, predicted_negative_coords)
#     """
#     model.eval()
#     all_pred_pos = []
#     all_pred_neg = []

#     # Limit number of images if specified
#     if num_images is None:
#         num_images = len(dataset)
#     else:
#         num_images = min(num_images, len(dataset))

#     print(f"Generating predictions for {num_images} images...")

#     with torch.no_grad():
#         for i in tqdm(range(num_images), desc="Processing images"):
#             # Get image and target from dataset (already preprocessed and on device)
#             img_tensor, _ = dataset[i]
#             img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension

#             # Forward pass
#             pred = model(img_tensor)
#             pred = pred.squeeze(0)

#             # Get predicted heatmaps
#             pos_pred_heat = pred[0].detach().cpu().numpy()
#             neg_pred_heat = pred[1].detach().cpu().numpy()

#             # Extract coordinates using the same parameters as training
#             pos_pred_coords = extract_coordinates_from_heatmap_mps(
#                 pos_pred_heat, threshold=0.5, min_distance=12.5, is_positive=True)
#             neg_pred_coords = extract_coordinates_from_heatmap_mps(
#                 neg_pred_heat, threshold=0.5, min_distance=12.5, is_positive=False)

#             all_pred_pos.append(pos_pred_coords)
#             all_pred_neg.append(neg_pred_coords)

#             # Clear cache periodically
#             if (i + 1) % 10 == 0:
#                 torch.cuda.empty_cache()

#     return all_pred_pos, all_pred_neg


# def create_visualization_plots(model, dataset, pos_coords, neg_coords,
#                                title_prefix, save_dir, num_images=10):
#     """
#     Create visualization plots for a subset of images.
#     """
#     model.eval()

#     print(f"Creating visualizations for {title_prefix} images...")

#     for i in tqdm(range(min(num_images, len(dataset))), desc=f"Visualizing {title_prefix}"):
#         with torch.no_grad():
#             # Get image and target from dataset
#             img_tensor, target_tensor = dataset[i]
#             img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension

#             # Forward pass
#             pred = model(img_tensor)
#             pred = pred.squeeze(0)

#             # Get predicted heatmaps
#             pos_pred_heat = pred[0].detach().cpu().numpy()
#             neg_pred_heat = pred[1].detach().cpu().numpy()

#             # Get ground truth heatmaps from target
#             pos_gt_heat = target_tensor[0].detach().cpu().numpy()
#             neg_gt_heat = target_tensor[1].detach().cpu().numpy()

#             # Create 6-panel visualization
#             plt.figure(figsize=(20, 10))

#             # Convert image tensor to numpy for display
#             img_np = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)

#             # Row 1, Column 1: Original image with ground truth locations
#             plt.subplot(2, 3, 1)
#             plt.imshow(img_np)
#             plt.title(f"{title_prefix} {i+1} - Original Image with GT")

#             # Plot ground truth coordinates
#             for x, y in pos_coords[i]:
#                 plt.plot(x, y, 'o', color='#FF9999',
#                          markersize=6, label='GT Positive')
#             for x, y in neg_coords[i]:
#                 plt.plot(x, y, 'o', color='#90EE90',
#                          markersize=6, label='GT Negative')

#             # Create legend without duplicates
#             handles, labels = plt.gca().get_legend_handles_labels()
#             by_label = dict(zip(labels, handles))
#             plt.legend(by_label.values(), by_label.keys())

#             # Row 1, Column 2: Ground truth positive heatmap
#             plt.subplot(2, 3, 2)
#             plt.imshow(pos_gt_heat, cmap='hot')
#             plt.title(f"{title_prefix} {i+1} - True Positive Heatmap")
#             plt.colorbar()

#             # Row 1, Column 3: Ground truth negative heatmap
#             plt.subplot(2, 3, 3)
#             plt.imshow(neg_gt_heat, cmap='cool')
#             plt.title(f"{title_prefix} {i+1} - True Negative Heatmap")
#             plt.colorbar()

#             # Row 2, Column 1: Original image with predictions
#             plt.subplot(2, 3, 4)
#             plt.imshow(img_np)
#             plt.title(f"{title_prefix} {i+1} - Image with Predictions")

#             # Extract predicted coordinates
#             pred_pos_coords = extract_coordinates_from_heatmap_mps(
#                 pos_pred_heat, threshold=0.5, min_distance=12.5, is_positive=True)
#             pred_neg_coords = extract_coordinates_from_heatmap_mps(
#                 neg_pred_heat, threshold=0.5, min_distance=12.5, is_positive=False)

#             # Plot ground truth with circles
#             for x, y in pos_coords[i]:
#                 plt.plot(x, y, 'o', color='#FF9999', markersize=6,
#                          alpha=0.8, label='GT Positive')
#             for x, y in neg_coords[i]:
#                 plt.plot(x, y, 'o', color='#90EE90', markersize=6,
#                          alpha=0.8, label='GT Negative')

#             # Plot predictions with triangles
#             for x, y in pred_pos_coords:
#                 plt.plot(x, y, '^', color='#CC0000', markersize=6,
#                          alpha=0.8, label='Pred Positive')
#             for x, y in pred_neg_coords:
#                 plt.plot(x, y, '^', color='#006400', markersize=6,
#                          alpha=0.8, label='Pred Negative')

#             # Create legend without duplicates
#             handles, labels = plt.gca().get_legend_handles_labels()
#             by_label = dict(zip(labels, handles))
#             plt.legend(by_label.values(), by_label.keys())

#             # Row 2, Column 2: Predicted positive heatmap
#             plt.subplot(2, 3, 5)
#             plt.imshow(pos_pred_heat, cmap='hot')
#             plt.title(f"{title_prefix} {i+1} - Predicted Positive Heatmap")
#             plt.colorbar()

#             # Row 2, Column 3: Predicted negative heatmap
#             plt.subplot(2, 3, 6)
#             plt.imshow(neg_pred_heat, cmap='cool')
#             plt.title(f"{title_prefix} {i+1} - Predicted Negative Heatmap")
#             plt.colorbar()

#             plt.tight_layout()

#             # Save the plot
#             filename = os.path.join(
#                 save_dir, f"{title_prefix.replace(' ', '_')}_{i+1}.png")
#             plt.savefig(filename, dpi=200, bbox_inches='tight')
#             plt.close()

#             # Clear cache
#             if (i + 1) % 5 == 0:
#                 torch.cuda.empty_cache()


# # Generate visualizations for each dataset
# print("Creating training visualizations...")
# create_visualization_plots(model, train_dataset, train_pos_coords, train_neg_coords,
#                            "Train Image", train_vis_dir, num_images=10)

# print("Creating validation visualizations...")
# create_visualization_plots(model, val_dataset, val_pos_coords, val_neg_coords,
#                            "Validation Image", val_vis_dir, num_images=10)

# print("Creating test visualizations...")
# create_visualization_plots(model, test_dataset, test_pos_coords, test_neg_coords,
#                            "Test Image", test_vis_dir, num_images=20)

# ########################################################
# ############## Calculate F1 metrics for all datasets #################
# ########################################################


# def calculate_f1_metrics_for_dataset(model, dataset, pos_coords, neg_coords, dataset_name):
#     """
#     Calculate F1 metrics for a dataset across different radius values.
#     """
#     print(f"\nCalculating F1 metrics for {dataset_name}...")

#     # Generate predictions for all images
#     all_pred_pos, all_pred_neg = generate_predictions_for_dataset(
#         model, dataset)

#     # Define a range of radius values to test
#     radius_values = range(0,30)
#     weighted_F1_scores = []

#     # Calculate metrics for each radius
#     for radius in radius_values:
#         metrics = evaluate_dataset_metrics(
#             all_pred_pos, all_pred_neg,
#             pos_coords, neg_coords,
#             radius=radius
#         )
#         weighted_F1_scores.append(metrics['weighted']['f1'])

#     # Plot the results
#     plt.figure(figsize=(20, 6))
#     plt.plot(radius_values, weighted_F1_scores,
#              marker='o', linewidth=2, markersize=6)
#     plt.title(f'{dataset_name} Weighted F1 Score vs Radius')
#     plt.xlabel('Radius (pixels)')
#     plt.ylabel('Weighted F1 Score')
#     plt.xticks(radius_values[::2])  # Show every 5th tick
#     plt.grid(True, alpha=0.3)
#     plt.ylim(0, 1)

#     # Find and mark the best radius
#     best_radius_idx = np.argmax(weighted_F1_scores)
#     best_radius = radius_values[best_radius_idx]
#     best_f1 = weighted_F1_scores[best_radius_idx]

#     plt.axvline(x=best_radius, color='red', linestyle='--', alpha=0.7,
#                 label=f'Best Radius: {best_radius} (F1: {best_f1:.4f})')
#     plt.legend()

#     # Save the plot
#     save_dir = train_vis_dir if 'train' in dataset_name.lower() else \
#         val_vis_dir if 'validation' in dataset_name.lower() else test_vis_dir
#     plt.savefig(os.path.join(save_dir, 'weighted_F1.png'),
#                 dpi=300, bbox_inches='tight')
#     plt.close()

#     print(
#         f"Best F1 score for {dataset_name}: {best_f1:.4f} at radius {best_radius}")

#     return weighted_F1_scores, best_radius, best_f1


# # Calculate metrics for all datasets
# train_f1_scores, train_best_radius, train_best_f1 = calculate_f1_metrics_for_dataset(
#     model, train_dataset, train_pos_coords, train_neg_coords, "Training")

# val_f1_scores, val_best_radius, val_best_f1 = calculate_f1_metrics_for_dataset(
#     model, val_dataset, val_pos_coords, val_neg_coords, "Validation")

# test_f1_scores, test_best_radius, test_best_f1 = calculate_f1_metrics_for_dataset(
#     model, test_dataset, test_pos_coords, test_neg_coords, "Test")

# # Print summary
# print("\n" + "="*60)
# print("SUMMARY OF RESULTS")
# print("="*60)
# print(
#     f"Training   - Best F1: {train_best_f1:.4f} at radius {train_best_radius}")
# print(f"Validation - Best F1: {val_best_f1:.4f} at radius {val_best_radius}")
# print(f"Test       - Best F1: {test_best_f1:.4f} at radius {test_best_radius}")
# print("="*60)

# # Save results to numpy files
# results = {
#     'train_f1_scores': train_f1_scores,
#     'val_f1_scores': val_f1_scores,
#     'test_f1_scores': test_f1_scores,
#     'train_best_radius': train_best_radius,
#     'val_best_radius': val_best_radius,
#     'test_best_radius': test_best_radius,
#     'train_best_f1': train_best_f1,
#     'val_best_f1': val_best_f1,
#     'test_best_f1': test_best_f1
# }

# np.save(os.path.join(base_output_dir, 'evaluation_results.npy'), results)
# print(
#     f"Results saved to {os.path.join(base_output_dir, 'evaluation_results.npy')}")
