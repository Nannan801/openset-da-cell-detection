# NETData Model Training Script
# Adapted from BCData_model_1_vectorized_newPlot.py for NETData/NETUF images
# Key differences:
# - Uses .mat files instead of .h5 files for coordinates
# - Filters to only positive (type 1) and negative (type 2) tumor cells
# - Handles 500x500 images with random 320x320 crops
# - Coordinates are scaled accordingly for each random crop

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
import scipy.io as sio
import time
from tqdm import tqdm
from scipy import ndimage
import torchvision.models as models
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import pairwise_distances
import torch.nn.functional as F
import torchvision.transforms as TF
from torch.utils.data import Dataset, DataLoader


# Create a directory with the script name
output_dir = "upper_bound_output"
os.makedirs(output_dir, exist_ok=True)


def is_mps_available():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def is_mps_built():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_built()


# --------------------------------------------
# 0. Set Random Seed for Reproducibility
# --------------------------------------------
# seed=42
# def set_seed(seed):
#     """
#     Sets the seed for reproducibility.
#     """
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
#     # These two settings are crucial for GPU reproducibility
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False


seed = 4750
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
print(f"Random seed set to {seed} for reproducible results")

# --------------------------------------------
# 1. Setup Device (CUDA > MPS > CPU)
# --------------------------------------------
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

print(f"Using device: {device}")
print(f"PyTorch version: {torch.__version__}")

# Create visualization directories
vis_dir = "visualizations_NETData_model"
train_vis_dir = os.path.join(vis_dir, "train")
val_vis_dir = os.path.join(vis_dir, "validation")
test_vis_dir = os.path.join(vis_dir, "test")

for directory in [vis_dir, train_vis_dir, val_vis_dir, test_vis_dir]:
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

# --------------------------------------------
# 2. NETData Dataset with Random Cropping
# --------------------------------------------


class NETDataOnTheFlyDataset(Dataset):
    """
    Dataset for NETData/NETUF images with random cropping.
    - Loads 500x500 images and applies random 320x320 crops
    - Filters coordinates to only include positive (type 1) and negative (type 2) tumors
    - Generates heatmaps on-the-fly for each random crop
    """

    def __init__(self, images_folder, data_split='train', num_images=None,
                 scaled_sigma=2.5, scaled_radius=7.5,crop_size=(500,500)):

        self.device = device
        self.original_size = (500, 500)  # NETData image size
        self.crop_size = crop_size      # Crop size for training
        self.scaled_sigma = scaled_sigma
        self.scaled_radius = scaled_radius

        # 1. Scan for image paths
        if os.path.basename(images_folder) in ['train', 'validation', 'test']:
            full_path = images_folder
        else:
            full_path = os.path.join(images_folder, data_split)

        self.image_files = sorted([os.path.join(full_path, f)
                                   for f in os.listdir(full_path)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if num_images:
            self.image_files = self.image_files[:num_images]

        # 2. Cache coordinates from .mat files
        self.cached_annotations = {}
        self.all_pos_coords = []  # For validation metrics
        self.all_neg_coords = []  # For validation metrics

        print(
            f"Caching {len(self.image_files)} annotations for {data_split} split...")
        for img_path in tqdm(self.image_files):
            base_name = os.path.splitext(os.path.basename(img_path))[0]

            # Load coordinates from .mat file
            mat_path = os.path.join(full_path, f"{base_name}_withcontour.mat")
            pos_coords_img = []
            neg_coords_img = []

            if os.path.exists(mat_path):
                try:
                    mat_data = sio.loadmat(mat_path)
                    if 'Centers' in mat_data and 'Labels' in mat_data:
                        # Shape: (2, N) - [x, y] coordinates
                        centers = mat_data['Centers']
                        # Shape: (N,) - cell type labels
                        labels = mat_data['Labels'][0]

                        # Filter coordinates by cell type
                        for i in range(len(labels)):
                            x, y = centers[0, i], centers[1, i]
                            if labels[i] == 1:  # Positive tumor
                                pos_coords_img.append([x, y])
                            elif labels[i] == 2:  # Negative tumor
                                neg_coords_img.append([x, y])
                            # Ignore type 3 (non-tumor cells)

                        pos_coords_img = np.array(
                            pos_coords_img) if pos_coords_img else np.array([]).reshape(0, 2)
                        neg_coords_img = np.array(
                            neg_coords_img) if neg_coords_img else np.array([]).reshape(0, 2)

                except Exception as e:
                    print(f"Error loading {mat_path}: {e}")
                    pos_coords_img = np.array([]).reshape(0, 2)
                    neg_coords_img = np.array([]).reshape(0, 2)

            key = os.path.basename(img_path)
            self.cached_annotations[key] = (pos_coords_img, neg_coords_img)
            self.all_pos_coords.append(pos_coords_img)
            self.all_neg_coords.append(neg_coords_img)

    def __len__(self):
        return len(self.image_files)

    def _generate_gpu_heatmap(self, coords, image_shape, sigma, radius):
        """Generate heatmap on GPU (same as original)"""
        H, W = image_shape

        if len(coords) == 0:
            return torch.zeros((H, W), dtype=torch.float32, device=self.device)

        coords_tensor = torch.as_tensor(
            coords, dtype=torch.float32, device=self.device)
        N = coords_tensor.shape[0]
        x_coords = coords_tensor[:, 0]
        y_coords = coords_tensor[:, 1]

        y_indices = torch.arange(0, H, device=self.device).view(H, 1).float()
        x_indices = torch.arange(0, W, device=self.device).view(1, W).float()

        y_grid_r = y_indices.view(H, 1, 1)
        x_grid_r = x_indices.view(1, W, 1)
        y_pts_r = y_coords.view(1, 1, N)
        x_pts_r = x_coords.view(1, 1, N)

        all_dist_sq = (y_grid_r - y_pts_r)**2 + (x_grid_r - x_pts_r)**2
        mask = all_dist_sq <= radius**2
        all_gaussians = torch.exp(-all_dist_sq / (2 * sigma**2))
        masked_gaussians = all_gaussians * mask.float()

        heatmap, _ = torch.max(masked_gaussians, dim=2)
        return heatmap

    def __getitem__(self, idx):
        # 1. Load image and coordinates
        img_path = self.image_files[idx]
        key = os.path.basename(img_path)
        pos_coords, neg_coords = self.cached_annotations[key]

        # 2. Load and process image
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img)  # Should be 500x500

        # 3. Generate random crop parameters
        crop_x = random.randint(
            0, self.original_size[1] - self.crop_size[1])  # 0 to 180
        crop_y = random.randint(
            0, self.original_size[0] - self.crop_size[0])  # 0 to 180

        # 4. Crop the image
        cropped_img = img_array[crop_y:crop_y+self.crop_size[0],
                                crop_x:crop_x+self.crop_size[1]]

        # 5. Adjust coordinates for the crop
        def adjust_coords_for_crop(coords, crop_x, crop_y, crop_size):
            if len(coords) == 0:
                return np.array([]).reshape(0, 2)

            adjusted_coords = []
            for x, y in coords:
                # Check if coordinate is within the crop
                if (crop_x <= x < crop_x + crop_size[1] and
                        crop_y <= y < crop_y + crop_size[0]):
                    # Adjust coordinate relative to crop
                    adj_x = x - crop_x
                    adj_y = y - crop_y
                    adjusted_coords.append([adj_x, adj_y])

            return np.array(adjusted_coords) if adjusted_coords else np.array([]).reshape(0, 2)

        pos_coords_cropped = adjust_coords_for_crop(
            pos_coords, crop_x, crop_y, self.crop_size)
        neg_coords_cropped = adjust_coords_for_crop(
            neg_coords, crop_x, crop_y, self.crop_size)

        # 6. Convert image to tensor
        img_array_norm = cropped_img.astype(np.float32) / 255.0
        img_array_norm = img_array_norm.transpose(2, 0, 1)
        img_tensor = torch.tensor(
            img_array_norm, dtype=torch.float32, device=self.device)

        # 7. Generate heatmaps on GPU
        pos_heat = self._generate_gpu_heatmap(pos_coords_cropped, self.crop_size,
                                              self.scaled_sigma, self.scaled_radius)
        neg_heat = self._generate_gpu_heatmap(neg_coords_cropped, self.crop_size,
                                              self.scaled_sigma, self.scaled_radius)

        # 8. Stack heatmaps
        target = torch.stack([pos_heat, neg_heat], dim=0)

        return img_tensor, target

# --------------------------------------------
# 3. Use the same ImprovedTumorModel and other functions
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
        self.up1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn_up1 = nn.BatchNorm2d(512)

        self.up2 = nn.Conv2d(512+128, 128, kernel_size=3, padding=1)
        self.bn_up2 = nn.BatchNorm2d(128)

        self.up3 = nn.Conv2d(128+64, 64, kernel_size=3, padding=1)
        self.bn_up3 = nn.BatchNorm2d(64)

        self.final = nn.Conv2d(64, 2, kernel_size=1)
        self.dropout = nn.Dropout2d(0.3)

    def forward(self, x):
        # Encoder
        x1 = F.relu(self.bn1(self.conv1(x)))  # [B, 64, 320, 320]
        skip1 = x1.clone()
        x1 = F.max_pool2d(x1, 2)  # [B, 64, 160, 160]
        x1 = self.dropout(x1)

        x2 = F.relu(self.bn2(self.conv2(x1)))  # [B, 128, 160, 160]
        skip2 = x2.clone()
        x2 = F.max_pool2d(x2, 2)  # [B, 128, 80, 80]
        x2 = self.dropout(x2)

        x3 = F.relu(self.bn3(self.conv3(x2)))  # [B, 256, 80, 80]

        # ASPP on features
        aspp_outputs = [F.relu(block(x3)) for block in self.aspp_blocks]
        aspp_out = torch.cat(aspp_outputs, dim=1)  # [B, 256*4=1024, 80, 80]

        # Combine conv3 output with ASPP
        decoder_input = torch.cat(
            [x3, aspp_out[:, :256, :, :]], dim=1)  # [B, 512, 80, 80]

        # First decoder block
        # [B, 512, 80, 80]
        x_up1 = F.relu(self.bn_up1(self.up1(decoder_input)))

        # First upsampling to 160x160
        x_up2 = F.interpolate(x_up1, scale_factor=2, mode='bilinear',
                              align_corners=False)  # [B, 512, 160, 160]
        x_up2 = torch.cat([x_up2, skip2], dim=1)  # [B, 512+128=640, 160, 160]
        x_up2 = F.relu(self.bn_up2(self.up2(x_up2)))  # [B, 128, 160, 160]
        x_up2 = self.dropout(x_up2)

        # Second upsampling to 320x320
        x_up3 = F.interpolate(x_up2, scale_factor=2, mode='bilinear',
                              align_corners=False)  # [B, 128, 320, 320]
        x_up3 = torch.cat([x_up3, skip1], dim=1)  # [B, 128+64=192, 320, 320]
        x_up3 = F.relu(self.bn_up3(self.up3(x_up3)))  # [B, 64, 320, 320]

        # Final 1x1 convolution
        output = self.final(x_up3)  # [B, 2, 320, 320]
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

# Use the same WeightedMSELoss class from original script


class WeightedMSELoss(nn.Module):
    def __init__(self, pos_weight=1, neg_weight=1, reg_weight=2,
                 same_location_weight=1, proximity_threshold=0.1,
                 max_distance=5):
        super(WeightedMSELoss, self).__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.reg_weight = reg_weight
        self.same_location_weight = same_location_weight
        self.proximity_threshold = proximity_threshold
        self.max_distance = max_distance

    def forward(self, outputs, targets):
        pos_outputs = outputs[:, 0]
        pos_targets = targets[:, 0]
        neg_outputs = outputs[:, 1]
        neg_targets = targets[:, 1]

        pos_loss = torch.mean((pos_outputs - pos_targets)**2) * self.pos_weight
        neg_loss = torch.mean((neg_outputs - neg_targets)**2) * self.neg_weight
        reg_loss = torch.mean(pos_outputs * neg_outputs) * self.reg_weight

        pos_proximity_loss = self._compute_proximity_loss(pos_outputs)
        neg_proximity_loss = self._compute_proximity_loss(neg_outputs)

        total_loss = pos_loss + neg_loss + reg_loss + \
            self.same_location_weight * \
            (pos_proximity_loss + neg_proximity_loss)

        return total_loss

    def _compute_proximity_loss(self, heatmap):
        strong_preds = (heatmap > self.proximity_threshold)

        if not torch.any(strong_preds):
            return torch.tensor(0.0, device=heatmap.device)

        shifts = []
        for dy in range(-self.max_distance, self.max_distance + 1):
            for dx in range(-self.max_distance, self.max_distance + 1):
                if dy == 0 and dx == 0: # omits (0,0)
                    continue
                if (dx**2 + dy**2) <= self.max_distance**2:
                    shifts.append((dy, dx))

        proximity_loss = torch.zeros_like(heatmap)

        for dy, dx in shifts:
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

            proximity_mask = strong_preds & shifted_strong
            proximity_loss[proximity_mask] += heatmap[proximity_mask] * \
                shifted[proximity_mask]

        return torch.mean(proximity_loss) / len(shifts) if len(shifts) > 0 else torch.tensor(0.0, device=heatmap.device)

# Use the same coordinate extraction and evaluation functions from original script


def extract_coordinates_from_heatmap_mps(heatmap, threshold_pos=0.85, threshold_neg=0.15, min_distance=25,
                                         is_positive=True, max_predictions=None):
    """Extract coordinates with improved non-maximum suppression using hardware acceleration.
    
    Args:
        heatmap: Input heatmap
        threshold_pos: Threshold for positive tumor detection
        threshold_neg: Threshold for negative tumor detection  
        min_distance: Minimum distance between detections
        is_positive: Whether this is a positive tumor heatmap
        max_predictions: Maximum number of predictions to return
    """
    if isinstance(heatmap, torch.Tensor):
        if heatmap.device.type != 'cpu':
            heatmap_np = heatmap.detach().cpu().numpy()
        else:
            heatmap_np = heatmap.numpy()
    else:
        heatmap_np = heatmap

    H, W = heatmap_np.shape
    coords = []

    local_max = ndimage.maximum_filter(heatmap_np, size=3)
    max_value = heatmap_np.max()
    
    # Use appropriate threshold based on cell type
    threshold = threshold_pos if is_positive else threshold_neg
    threshold_use = max_value * threshold
    max_points = ((heatmap_np == local_max) & (heatmap_np > threshold_use))

    y_indices, x_indices = np.where(max_points)
    values = heatmap_np[max_points]

    potential_points = [(x, y, val)
                        for x, y, val in zip(x_indices, y_indices, values)]
    potential_points.sort(key=lambda p: p[2], reverse=True)

    if is_positive:
        actual_min_distance = min_distance * 0.8
    else:
        actual_min_distance = min_distance * 1

    while potential_points:
        x, y, val = potential_points.pop(0)
        coords.append((x, y))
        potential_points = [p for p in potential_points
                            if (p[0] - x)**2 + (p[1] - y)**2 > actual_min_distance**2]

    return np.array(coords)


def compute_paper_metrics_duplicate(pred_coords, gt_coords, radius=21):
    """Compute metrics based on the radius criterion."""
    if len(pred_coords) == 0 and len(gt_coords) == 0:
        return 0, 0, 0
    if len(pred_coords) == 0:
        return 0, 0, len(gt_coords)
    if len(gt_coords) == 0:
        return 0, len(pred_coords), 0

    distance_matrix = pairwise_distances(
        pred_coords, gt_coords, metric='euclidean')

    TP = 0
    FP = 0
    gt_matched = np.zeros(len(gt_coords), dtype=bool)

    for pred_idx in range(len(pred_coords)):
        distances = distance_matrix[pred_idx]
        closest_gt_idx = np.argmin(distances)
        min_distance = distances[closest_gt_idx]

        if min_distance <= radius:
            if not gt_matched[closest_gt_idx]:
                TP += 1
                gt_matched[closest_gt_idx] = True
            else:
                FP += 1
        else:
            FP += 1

    FN = np.sum(~gt_matched)
    return TP, FP, FN


def evaluate_dataset_metrics(pos_pred_coords, neg_pred_coords, pos_gt_coords, neg_gt_coords, radius=11):
    """Evaluate entire dataset metrics using the paper's criteria"""
    pos_tp = pos_fp = pos_fn = 0
    neg_tp = neg_fp = neg_fn = 0

    for i in range(len(pos_pred_coords)):
        tp, fp, fn = compute_paper_metrics_duplicate(
            pos_pred_coords[i], pos_gt_coords[i], radius)
        pos_tp += tp
        pos_fp += fp
        pos_fn += fn

        tp, fp, fn = compute_paper_metrics_duplicate(
            neg_pred_coords[i], neg_gt_coords[i], radius)
        neg_tp += tp
        neg_fp += fp
        neg_fn += fn

    pos_precision = pos_tp / (pos_tp + pos_fp) if (pos_tp + pos_fp) > 0 else 0
    pos_recall = pos_tp / (pos_tp + pos_fn) if (pos_tp + pos_fn) > 0 else 0
    pos_f1 = 2 * pos_precision * pos_recall / \
        (pos_precision + pos_recall) if (pos_precision + pos_recall) > 0 else 0

    neg_precision = neg_tp / (neg_tp + neg_fp) if (neg_tp + neg_fp) > 0 else 0
    neg_recall = neg_tp / (neg_tp + neg_fn) if (neg_tp + neg_fn) > 0 else 0
    neg_f1 = 2 * neg_precision * neg_recall / \
        (neg_precision + neg_recall) if (neg_precision + neg_recall) > 0 else 0

    total_pos = sum(len(coords) for coords in pos_gt_coords)
    total_neg = sum(len(coords) for coords in neg_gt_coords)
    total = total_pos + total_neg

    pos_weight = total_pos / total if total > 0 else 0
    neg_weight = total_neg / total if total > 0 else 0

    weighted_precision = pos_weight * pos_precision + neg_weight * neg_precision
    weighted_recall = pos_weight * pos_recall + neg_weight * neg_recall
    weighted_f1 = pos_weight * pos_f1 + neg_weight * neg_f1

    metrics = {
        'positive': {
            'TP': pos_tp, 'FP': pos_fp, 'FN': pos_fn,
            'precision': pos_precision, 'recall': pos_recall, 'f1': pos_f1
        },
        'negative': {
            'TP': neg_tp, 'FP': neg_fp, 'FN': neg_fn,
            'precision': neg_precision, 'recall': neg_recall, 'f1': neg_f1
        },
        'weighted': {
            'precision': weighted_precision, 'recall': weighted_recall, 'f1': weighted_f1
        }
    }

    return metrics

# --------------------------------------------
# 4. Training Function (adapted for NETData)
# --------------------------------------------


def train_model_mps(model, train_dataset, val_dataset, val_pos_coords, val_neg_coords, num_epochs=5000, batch_size=1):
    """Train the tumor detection model using NETData with random cropping."""
    criterion = WeightedMSELoss(pos_weight=1, neg_weight=1, reg_weight=2,
                                same_location_weight=1, proximity_threshold=0.1, max_distance=5)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                     factor=0.25, patience=5)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=False)

    model.train()
    model.to(device)

    print(f"Starting training on {device} with batch size {batch_size}...")
    start_time = time.time()

    best_weighted_f1 = 0.0
    best_model_state = None
    patience = 2000
    patience_counter = 0
    plot_train_losses = []
    plot_val_losses = []
    plot_val_weighted_f1s = []
    plot_epochs = []
    last_plot_epoch = 0

    epoch_start_times = []
    epoch_end_times = []
    epoch_durations = []

    def save_timing_data_realtime():
        np.save(os.path.join(output_dir, 'epoch_start_times.npy'),
                np.array(epoch_start_times))
        np.save(os.path.join(output_dir, 'epoch_end_times.npy'),
                np.array(epoch_end_times))
        np.save(os.path.join(output_dir, 'epoch_durations.npy'),
                np.array(epoch_durations))
        print(f"Timing data updated after epoch {len(epoch_durations)}")

    # For validation metrics, we need to collect coordinates from all crops
    # Since we're using random crops, we'll evaluate on a fixed set of crops per validation image
    def collect_validation_coords_for_metrics():
        """Collect coordinates from validation dataset for metrics calculation"""
        val_pos_coords_collected = []
        val_neg_coords_collected = []

        # For each validation image, we'll use the center crop for consistent evaluation
        for i in range(len(val_dataset)):
            img_path = val_dataset.image_files[i]
            key = os.path.basename(img_path)
            pos_coords, neg_coords = val_dataset.cached_annotations[key]

            # Use center crop coordinates for evaluation
            center_x = (
                val_dataset.original_size[1] - val_dataset.crop_size[1]) // 2
            center_y = (
                val_dataset.original_size[0] - val_dataset.crop_size[0]) // 2

            def adjust_coords_for_center_crop(coords, crop_x, crop_y, crop_size):
                if len(coords) == 0:
                    return np.array([]).reshape(0, 2)

                adjusted_coords = []
                for x, y in coords:
                    if (crop_x <= x < crop_x + crop_size[1] and
                            crop_y <= y < crop_y + crop_size[0]):
                        adj_x = x - crop_x
                        adj_y = y - crop_y
                        adjusted_coords.append([adj_x, adj_y])

                return np.array(adjusted_coords) if adjusted_coords else np.array([]).reshape(0, 2)

            pos_coords_center = adjust_coords_for_center_crop(
                pos_coords, center_x, center_y, val_dataset.crop_size)
            neg_coords_center = adjust_coords_for_center_crop(
                neg_coords, center_x, center_y, val_dataset.crop_size)

            val_pos_coords_collected.append(pos_coords_center)
            val_neg_coords_collected.append(neg_coords_center)

        return val_pos_coords_collected, val_neg_coords_collected

    val_pos_coords_for_metrics, val_neg_coords_for_metrics = collect_validation_coords_for_metrics()

    try:
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            epoch_start_times.append(epoch_start_time)

            # Training phase
            model.train()
            epoch_loss = 0.0

            progress_bar = tqdm(
                train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch_imgs, batch_targets in progress_bar:
                outputs = model(batch_imgs)
                loss = criterion(outputs, batch_targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_imgs.size(0)
                progress_bar.set_postfix(loss=loss.item())

                if progress_bar.n % 10 == 0:
                    torch.cuda.empty_cache()

            avg_loss = epoch_loss / len(train_dataset)

            # Validation phase (every 5 epochs)
            if (epoch + 1) % 5 == 0:
                model.eval()
                val_loss = 0.0
                all_val_pos_preds = []
                all_val_neg_preds = []

                with torch.no_grad():
                    # For validation, we'll use center crops for consistent evaluation
                    for i in range(len(val_dataset)):
                        # Get center crop for this validation image
                        img_path = val_dataset.image_files[i]
                        img = Image.open(img_path).convert('RGB')
                        img_array = np.array(img)

                        center_x = (
                            val_dataset.original_size[1] - val_dataset.crop_size[1]) // 2
                        center_y = (
                            val_dataset.original_size[0] - val_dataset.crop_size[0]) // 2

                        cropped_img = img_array[center_y:center_y+val_dataset.crop_size[0],
                                                center_x:center_x+val_dataset.crop_size[1]]

                        img_array_norm = cropped_img.astype(np.float32) / 255.0
                        img_array_norm = img_array_norm.transpose(2, 0, 1)
                        img_tensor = torch.tensor(
                            img_array_norm, dtype=torch.float32, device=device).unsqueeze(0)

                        val_outputs = model(img_tensor)

                        pos_pred_heat = val_outputs[0, 0].cpu().numpy()
                        neg_pred_heat = val_outputs[0, 1].cpu().numpy()

                        # Use validation thresholds (can be different from final evaluation)
                        val_threshold_pos = 0.85
                        val_threshold_neg = 0.15
                        
                        pos_pred_coords = extract_coordinates_from_heatmap_mps(
                            pos_pred_heat, threshold_pos=val_threshold_pos, threshold_neg=val_threshold_neg, min_distance=12.5, is_positive=True)
                        neg_pred_coords = extract_coordinates_from_heatmap_mps(
                            neg_pred_heat, threshold_pos=val_threshold_pos, threshold_neg=val_threshold_neg, min_distance=12.5, is_positive=False)

                        all_val_pos_preds.append(pos_pred_coords)
                        all_val_neg_preds.append(neg_pred_coords)

                # Calculate validation metrics
                val_metrics = evaluate_dataset_metrics(
                    all_val_pos_preds, all_val_neg_preds,
                    val_pos_coords_for_metrics, val_neg_coords_for_metrics,
                    radius=11
                )
                val_weighted_f1 = val_metrics['weighted']['f1']
                val_pos_metrics = val_metrics['positive']
                val_neg_metrics = val_metrics['negative']

                avg_val_loss = 0.0  # We're not calculating val loss for simplicity

                # Best model saving
                if val_weighted_f1 > best_weighted_f1:
                    best_weighted_f1 = val_weighted_f1
                    best_model_state = model.state_dict().copy()
                    print(
                        f"New best model saved with weighted F1: {best_weighted_f1:.6f}")
                    patience_counter = 0
                    torch.save(model.state_dict(), os.path.join(
                        output_dir, "intermediate_best_model.pth"))
                else:
                    patience_counter += 1
                    print(
                        f"No improvement for {patience_counter} epochs. Best weighted F1: {best_weighted_f1:.6f}")
                    if patience_counter >= patience:
                        print(f"Early stopping after {epoch+1} epochs")
                        break

                scheduler.step(val_weighted_f1)

                print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_loss:.6f}, "
                      f"Val Weighted F1: {val_weighted_f1:.6f}, Pos F1: {val_pos_metrics['f1']:.6f}, Neg F1: {val_neg_metrics['f1']:.6f}")
            else:
                val_weighted_f1 = 0.0
                val_pos_metrics = {'f1': 0.0}
                val_neg_metrics = {'f1': 0.0}
                avg_val_loss = 0.0
                print(
                    f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_loss:.6f} (No validation this epoch)")

            # Plot recording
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

            # Record epoch timing
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_end_times.append(epoch_end_time)
            epoch_durations.append(epoch_duration)

            print(f"Epoch {epoch+1} completed in {epoch_duration:.2f} seconds")
            save_timing_data_realtime()

            # Visualize predictions (every 5 epochs)
            if (epoch+1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    sample_img, _ = train_dataset[0]
                    sample_img = sample_img.unsqueeze(0)
                    pred = model(sample_img)
                    pred = pred.squeeze(0)

                    pos_pred_heat = pred[0].detach().cpu().numpy()
                    neg_pred_heat = pred[1].detach().cpu().numpy()

                    print(f"Epoch {epoch+1} - Max pos value: {np.max(pos_pred_heat):.4f}, " +
                          f"Max neg value: {np.max(neg_pred_heat):.4f}")
                model.train()

    except RuntimeError as e:
        print(f"Error during training: {e}")
        torch.cuda.empty_cache()

    training_time = time.time() - start_time
    print(f"Training completed in {training_time/60:.2f} minutes")

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(
            f"Loaded best model with weighted validation F1 score: {best_weighted_f1:.6f}")

    # Save model and results
    torch.save(model.state_dict(), os.path.join(
        output_dir, "model_best_F1.pth"))
    torch.save(model, os.path.join(output_dir, "model_best_F1_full.pth"))

    # Save training history
    np.save(os.path.join(output_dir, 'training_epochs.npy'),
            np.array(plot_epochs))
    np.save(os.path.join(output_dir, 'training_losses.npy'),
            np.array(plot_train_losses))
    np.save(os.path.join(output_dir, 'validation_losses.npy'),
            np.array(plot_val_losses))
    np.save(os.path.join(output_dir, 'validation_f1_scores.npy'),
            np.array(plot_val_weighted_f1s))

    # Create plots
    plt.figure(figsize=(10, 6))
    plt.plot(plot_epochs, plot_train_losses, 'b-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'training_loss_curve.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(plot_epochs, plot_val_weighted_f1s,
             'g-', label='Weighted Validation F1')
    plt.title('Weighted Validation F1 Score')
    plt.xlabel('Epochs')
    plt.ylabel('F1 Score')
    plt.axhline(y=best_weighted_f1, color='r', linestyle='--',
                label=f'Best F1: {best_weighted_f1:.4f}')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'validation_f1_curve.png'),
                dpi=300, bbox_inches='tight')
    plt.close()

    print("Training completed and results saved!")
    return model

# --------------------------------------------
# 5. Main Execution
# --------------------------------------------


def main(batch_size=1):
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS available: {is_mps_available()}")

    # Define paths for NETData
    train_images_folder = 'NETData/NETUF/train'
    val_images_folder = 'NETData/NETUF/validation'
    test_images_folder = 'NETData/NETUF/test'

    # Parameters for heatmap generation (same as BCData)
    scaled_radius = 15
    scaled_sigma = 5

    # Create datasets
    print("Initializing NETData Training Dataset...")
    train_dataset = NETDataOnTheFlyDataset(train_images_folder, data_split='train', num_images=None,
                                           scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

    print("Initializing NETData Validation Dataset...")
    val_dataset = NETDataOnTheFlyDataset(val_images_folder, data_split='validation', num_images=None,
                                         scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

    # Get coordinate lists for validation metrics
    val_pos_coords = val_dataset.all_pos_coords
    val_neg_coords = val_dataset.all_neg_coords

    # Initialize model
    model = ImprovedTumorModel()
    init_weights(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"ImprovedTumorModel initialized with {total_params:,} parameters")

    # Train model
    model = train_model_mps(
        model, train_dataset, val_dataset, val_pos_coords, val_neg_coords,
        num_epochs=1000, batch_size=batch_size
    )

    print("\nNETData training completed successfully!")
    print(
        f"Best model saved to: {os.path.join(output_dir, 'model_best_F1.pth')}")


if __name__ == "__main__":
    #set_seed(seed)
    multiprocessing.set_start_method('spawn', force=True)
    main(batch_size=4)
    print("\nNETData model training script execution completed successfully!")

# ########################################################
# ############## load model and make plots #################
# ########################################################

# # Load the trained model
# model = ImprovedTumorModel()
# model.load_state_dict(torch.load(
#     f'{output_dir}/intermediate_best_model.pth', map_location='cpu'))
# model.to(device)  # Move the model to the device after loading

# # Define the base output directory
# base_output_dir = output_dir

# # Create directories for saving plots
# train_vis_dir = os.path.join(base_output_dir, 'train_500')
# val_vis_dir = os.path.join(base_output_dir, 'val_500')
# test_vis_dir = os.path.join(base_output_dir, 'test_500')

# # Create the directories if they do not exist
# os.makedirs(train_vis_dir, exist_ok=True)
# os.makedirs(val_vis_dir, exist_ok=True)
# os.makedirs(test_vis_dir, exist_ok=True)

# # Use the SAME parameters as training
# scaled_radius = 15  # This will be divided by 2 in the dataset
# scaled_sigma = 5    # This will be divided by 2 in the dataset

# # Create the SAME datasets used for training to ensure consistency
# print("Creating NETData training dataset (same as training)...")
# train_dataset = NETDataOnTheFlyDataset('NETData/NETUF/train', data_split='train', num_images=None,
#                                        scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# print("Creating NETData validation dataset (same as training)...")
# val_dataset = NETDataOnTheFlyDataset('NETData/NETUF/validation', data_split='validation', num_images=None,
#                                      scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# print("Creating NETData test dataset (same as training)...")
# test_dataset = NETDataOnTheFlyDataset('NETData/NETUF/test', data_split='test', num_images=None,
#                                       scaled_sigma=(scaled_sigma/2), scaled_radius=(scaled_radius/2))

# # Get the coordinate lists for metrics calculation
# train_pos_coords = train_dataset.all_pos_coords
# train_neg_coords = train_dataset.all_neg_coords
# val_pos_coords = val_dataset.all_pos_coords
# val_neg_coords = val_dataset.all_neg_coords
# test_pos_coords = test_dataset.all_pos_coords
# test_neg_coords = test_dataset.all_neg_coords


# def generate_predictions_for_dataset_netdata(model, dataset, num_images=None, use_center_crop=True, threshold_pos=0.85, threshold_neg=0.15):
#     """
#     Generate predictions for NETData dataset using center crops for consistent evaluation.

#     Args:
#         model: Trained model
#         dataset: NETDataOnTheFlyDataset object
#         num_images: Number of images to process (None for all)
#         use_center_crop: Whether to use center crop for consistent evaluation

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

#     print(f"Generating predictions for {num_images} NETData images...")

#     with torch.no_grad():
#         for i in tqdm(range(num_images), desc="Processing images"):
#             if use_center_crop:
#                 # Use center crop for consistent evaluation (same as validation)
#                 img_path = dataset.image_files[i]
#                 img = Image.open(img_path).convert('RGB')
#                 img_array = np.array(img)

#                 center_x = (
#                     dataset.original_size[1] - dataset.crop_size[1]) // 2
#                 center_y = (
#                     dataset.original_size[0] - dataset.crop_size[0]) // 2

#                 cropped_img = img_array[center_y:center_y+dataset.crop_size[0],
#                                         center_x:center_x+dataset.crop_size[1]]

#                 img_array_norm = cropped_img.astype(np.float32) / 255.0
#                 img_array_norm = img_array_norm.transpose(2, 0, 1)
#                 img_tensor = torch.tensor(
#                     img_array_norm, dtype=torch.float32, device=device).unsqueeze(0)
#             else:
#                 # Use random crop (from dataset)
#                 img_tensor, _ = dataset[i]
#                 img_tensor = img_tensor.unsqueeze(0)

#             # Forward pass
#             pred = model(img_tensor)
#             pred = pred.squeeze(0)

#             # Get predicted heatmaps
#             pos_pred_heat = pred[0].detach().cpu().numpy()
#             neg_pred_heat = pred[1].detach().cpu().numpy()

#             # Extract coordinates using the same parameters as training
#             pos_pred_coords = extract_coordinates_from_heatmap_mps(
#                 pos_pred_heat, threshold_pos=threshold_pos, threshold_neg=threshold_neg, min_distance=12.5, is_positive=True)
#             neg_pred_coords = extract_coordinates_from_heatmap_mps(
#                 neg_pred_heat, threshold_pos=threshold_pos, threshold_neg=threshold_neg, min_distance=12.5, is_positive=False)

#             all_pred_pos.append(pos_pred_coords)
#             all_pred_neg.append(neg_pred_coords)

#             # Clear cache periodically
#             if (i + 1) % 10 == 0:
#                 torch.cuda.empty_cache()

#     return all_pred_pos, all_pred_neg


# def create_visualization_plots_netdata(model, dataset, pos_coords, neg_coords,
#                                        title_prefix, save_dir, num_images=10, use_center_crop=True, threshold_pos=0.85, threshold_neg=0.15):
#     """
#     Create visualization plots for NETData images with 320x320 crops.
#     """
#     model.eval()

#     print(f"Creating visualizations for {title_prefix} images...")

#     for i in tqdm(range(min(num_images, len(dataset))), desc=f"Visualizing {title_prefix}"):
#         with torch.no_grad():
#             if use_center_crop:
#                 # Use center crop for consistent visualization
#                 img_path = dataset.image_files[i]
#                 img = Image.open(img_path).convert('RGB')
#                 img_array = np.array(img)

#                 center_x = (
#                     dataset.original_size[1] - dataset.crop_size[1]) // 2
#                 center_y = (
#                     dataset.original_size[0] - dataset.crop_size[0]) // 2

#                 cropped_img = img_array[center_y:center_y+dataset.crop_size[0],
#                                         center_x:center_x+dataset.crop_size[1]]

#                 img_array_norm = cropped_img.astype(np.float32) / 255.0
#                 img_array_norm = img_array_norm.transpose(2, 0, 1)
#                 img_tensor = torch.tensor(
#                     img_array_norm, dtype=torch.float32, device=device)

#                 # Get GT coordinates for center crop
#                 key = os.path.basename(img_path)
#                 pos_coords_orig, neg_coords_orig = dataset.cached_annotations[key]

#                 def adjust_coords_for_center_crop(coords, crop_x, crop_y, crop_size):
#                     if len(coords) == 0:
#                         return np.array([]).reshape(0, 2)
#                     adjusted_coords = []
#                     for x, y in coords:
#                         if (crop_x <= x < crop_x + crop_size[1] and
#                                 crop_y <= y < crop_y + crop_size[0]):
#                             adj_x = x - crop_x
#                             adj_y = y - crop_y
#                             adjusted_coords.append([adj_x, adj_y])
#                     return np.array(adjusted_coords) if adjusted_coords else np.array([]).reshape(0, 2)

#                 pos_coords_cropped = adjust_coords_for_center_crop(
#                     pos_coords_orig, center_x, center_y, dataset.crop_size)
#                 neg_coords_cropped = adjust_coords_for_center_crop(
#                     neg_coords_orig, center_x, center_y, dataset.crop_size)

#                 # Generate GT heatmaps for center crop
#                 pos_gt_heat = dataset._generate_gpu_heatmap(pos_coords_cropped, dataset.crop_size,
#                                                             dataset.scaled_sigma, dataset.scaled_radius).cpu().numpy()
#                 neg_gt_heat = dataset._generate_gpu_heatmap(neg_coords_cropped, dataset.crop_size,
#                                                             dataset.scaled_sigma, dataset.scaled_radius).cpu().numpy()
#             else:
#                 # Use random crop from dataset
#                 img_tensor, target_tensor = dataset[i]
#                 pos_gt_heat = target_tensor[0].detach().cpu().numpy()
#                 neg_gt_heat = target_tensor[1].detach().cpu().numpy()

#                 # For random crop, we need to extract coordinates from heatmaps
#                 from scipy.ndimage import maximum_filter
#                 pos_local_max = maximum_filter(pos_gt_heat, size=3)
#                 pos_peaks = (pos_gt_heat == pos_local_max) & (
#                     pos_gt_heat > 0.1)
#                 pos_y, pos_x = np.where(pos_peaks)
#                 pos_coords_cropped = np.column_stack([pos_x, pos_y]) if len(
#                     pos_x) > 0 else np.array([]).reshape(0, 2)

#                 neg_local_max = maximum_filter(neg_gt_heat, size=3)
#                 neg_peaks = (neg_gt_heat == neg_local_max) & (
#                     neg_gt_heat > 0.1)
#                 neg_y, neg_x = np.where(neg_peaks)
#                 neg_coords_cropped = np.column_stack([neg_x, neg_y]) if len(
#                     neg_x) > 0 else np.array([]).reshape(0, 2)

#             img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension

#             # Forward pass
#             pred = model(img_tensor)
#             pred = pred.squeeze(0)

#             # Get predicted heatmaps
#             pos_pred_heat = pred[0].detach().cpu().numpy()
#             neg_pred_heat = pred[1].detach().cpu().numpy()

#             # Create 6-panel visualization
#             plt.figure(figsize=(20, 10))

#             # Convert image tensor to numpy for display
#             img_np = img_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)

#             # Row 1, Column 1: Original image with ground truth locations
#             plt.subplot(2, 3, 1)
#             plt.imshow(img_np)
#             plt.title(f"{title_prefix} {i+1} - Crop (320x320) with GT")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')

#             # Plot ground truth coordinates
#             for x, y in pos_coords_cropped:
#                 plt.plot(x, y, 'o', color='#FF9999',
#                          markersize=6, label='GT Positive')
#             for x, y in neg_coords_cropped:
#                 plt.plot(x, y, 'o', color='#90EE90',
#                          markersize=6, label='GT Negative')

#             # Create legend without duplicates
#             handles, labels = plt.gca().get_legend_handles_labels()
#             by_label = dict(zip(labels, handles))
#             if by_label:
#                 plt.legend(by_label.values(), by_label.keys())

#             # Row 1, Column 2: Ground truth positive heatmap
#             plt.subplot(2, 3, 2)
#             plt.imshow(pos_gt_heat, cmap='hot')
#             plt.title(f"GT Positive Heatmap\nMax: {np.max(pos_gt_heat):.3f}")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')
#             plt.colorbar()

#             # Row 1, Column 3: Ground truth negative heatmap
#             plt.subplot(2, 3, 3)
#             plt.imshow(neg_gt_heat, cmap='cool')
#             plt.title(f"GT Negative Heatmap\nMax: {np.max(neg_gt_heat):.3f}")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')
#             plt.colorbar()

#             # Row 2, Column 1: Original image with predictions
#             plt.subplot(2, 3, 4)
#             plt.imshow(img_np)
#             plt.title(f"Crop with GT + Predictions")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')

#             # Extract predicted coordinates
#             pred_pos_coords = extract_coordinates_from_heatmap_mps(
#                 pos_pred_heat, threshold_pos=threshold_pos, threshold_neg=threshold_neg, min_distance=12.5, is_positive=True)
#             pred_neg_coords = extract_coordinates_from_heatmap_mps(
#                 neg_pred_heat, threshold_pos=threshold_pos, threshold_neg=threshold_neg, min_distance=12.5, is_positive=False)

#             # Plot ground truth with circles
#             for x, y in pos_coords_cropped:
#                 plt.plot(x, y, 'o', color='#FF9999', markersize=6,
#                          alpha=0.8, label='GT Positive')
#             for x, y in neg_coords_cropped:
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
#             if by_label:
#                 plt.legend(by_label.values(), by_label.keys())

#             # Row 2, Column 2: Predicted positive heatmap
#             plt.subplot(2, 3, 5)
#             plt.imshow(pos_pred_heat, cmap='hot')
#             plt.title(
#                 f"Pred Positive Heatmap\nMax: {np.max(pos_pred_heat):.3f}")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')
#             plt.colorbar()

#             # Row 2, Column 3: Predicted negative heatmap
#             plt.subplot(2, 3, 6)
#             plt.imshow(neg_pred_heat, cmap='cool')
#             plt.title(
#                 f"Pred Negative Heatmap\nMax: {np.max(neg_pred_heat):.3f}")
#             plt.xlabel('X (pixels)')
#             plt.ylabel('Y (pixels)')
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


# # Define thresholds for coordinate extraction
# threshold_pos = 0.85  # Threshold for positive tumor detection
# threshold_neg = 0.15  # Threshold for negative tumor detection

# # Generate visualizations for each dataset using center crops for consistency
# print("Creating NETData training visualizations...")
# create_visualization_plots_netdata(model, train_dataset, train_pos_coords, train_neg_coords,
#                                    "Train Image", train_vis_dir, num_images=10, use_center_crop=True,
#                                    threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# print("Creating NETData validation visualizations...")
# create_visualization_plots_netdata(model, val_dataset, val_pos_coords, val_neg_coords,
#                                    "Validation Image", val_vis_dir, num_images=10, use_center_crop=True,
#                                    threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# print("Creating NETData test visualizations...")
# create_visualization_plots_netdata(model, test_dataset, test_pos_coords, test_neg_coords,
#                                    "Test Image", test_vis_dir, num_images=20, use_center_crop=True,
#                                    threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# ########################################################
# ############## Calculate F1 metrics for all datasets #################
# ########################################################


# def calculate_f1_metrics_for_dataset_netdata(model, dataset, pos_coords, neg_coords, dataset_name, threshold_pos=0.85, threshold_neg=0.15):
#     """
#     Calculate F1 metrics for NETData dataset across different radius values using center crops.
#     """
#     print(f"\nCalculating F1 metrics for NETData {dataset_name}...")

#     # Generate predictions for all images using center crops for consistency
#     all_pred_pos, all_pred_neg = generate_predictions_for_dataset_netdata(
#         model, dataset, use_center_crop=True, threshold_pos=threshold_pos, threshold_neg=threshold_neg)

#     # Get center crop coordinates for evaluation (same as validation logic)
#     center_pos_coords = []
#     center_neg_coords = []

#     for i in range(len(dataset)):
#         img_path = dataset.image_files[i]
#         key = os.path.basename(img_path)
#         pos_coords_orig, neg_coords_orig = dataset.cached_annotations[key]

#         center_x = (dataset.original_size[1] - dataset.crop_size[1]) // 2
#         center_y = (dataset.original_size[0] - dataset.crop_size[0]) // 2

#         def adjust_coords_for_center_crop(coords, crop_x, crop_y, crop_size):
#             if len(coords) == 0:
#                 return np.array([]).reshape(0, 2)
#             adjusted_coords = []
#             for x, y in coords:
#                 if (crop_x <= x < crop_x + crop_size[1] and
#                         crop_y <= y < crop_y + crop_size[0]):
#                     adj_x = x - crop_x
#                     adj_y = y - crop_y
#                     adjusted_coords.append([adj_x, adj_y])
#             return np.array(adjusted_coords) if adjusted_coords else np.array([]).reshape(0, 2)

#         pos_coords_center = adjust_coords_for_center_crop(
#             pos_coords_orig, center_x, center_y, dataset.crop_size)
#         neg_coords_center = adjust_coords_for_center_crop(
#             neg_coords_orig, center_x, center_y, dataset.crop_size)

#         center_pos_coords.append(pos_coords_center)
#         center_neg_coords.append(neg_coords_center)

#     # Define a range of radius values to test
#     radius_values = range(0, 30)
#     weighted_F1_scores = []

#     # Calculate metrics for each radius
#     for radius in radius_values:
#         metrics = evaluate_dataset_metrics(
#             all_pred_pos, all_pred_neg,
#             center_pos_coords, center_neg_coords,
#             radius=radius
#         )
#         weighted_F1_scores.append(metrics['weighted']['f1'])

#     # Plot the results
#     plt.figure(figsize=(20, 6))
#     plt.plot(radius_values, weighted_F1_scores,
#              marker='o', linewidth=2, markersize=6)
#     plt.title(
#         f'NETData {dataset_name} Weighted F1 Score vs Radius (Center Crop)')
#     plt.xlabel('Radius (pixels)')
#     plt.ylabel('Weighted F1 Score')
#     plt.xticks(radius_values[::2])  # Show every 2nd tick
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
#     plt.savefig(os.path.join(save_dir, 'weighted_F1_netdata.png'),
#                 dpi=300, bbox_inches='tight')
#     plt.close()

#     print(
#         f"Best F1 score for NETData {dataset_name}: {best_f1:.4f} at radius {best_radius}")

#     return weighted_F1_scores, best_radius, best_f1


# # Calculate metrics for all NETData datasets using center crops (only pos/neg for final evaluation)
# train_f1_scores, train_best_radius, train_best_f1 = calculate_f1_metrics_for_dataset_netdata(
#     model, train_dataset, train_pos_coords, train_neg_coords, "Training",
#     threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# val_f1_scores, val_best_radius, val_best_f1 = calculate_f1_metrics_for_dataset_netdata(
#     model, val_dataset, val_pos_coords, val_neg_coords, "Validation",
#     threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# test_f1_scores, test_best_radius, test_best_f1 = calculate_f1_metrics_for_dataset_netdata(
#     model, test_dataset, test_pos_coords, test_neg_coords, "Test",
#     threshold_pos=threshold_pos, threshold_neg=threshold_neg)

# # Print summary
# print("\n" + "="*60)
# print("NETDATA EVALUATION RESULTS SUMMARY")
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

# np.save(os.path.join(base_output_dir, 'netdata_evaluation_results.npy'), results)
# print(
#     f"NETData results saved to {os.path.join(base_output_dir, 'netdata_evaluation_results.npy')}")

# print("\nNETData model evaluation completed successfully!")
