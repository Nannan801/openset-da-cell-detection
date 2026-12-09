from da_utilities import OptimizerManager, pixel_wise_bce, weighted_pixel_wise_entropy, set_gpu
from da_data_gpu import CellDataset, DomainAdaptationDataset, create_domain_adaptation_datasets
from da_networks import UnetEncoder, UnetDecoder, FineSeparator, PatchDiscriminator
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import pairwise_distances  # <-- CORRECTED IMPORT
import scipy.ndimage as ndimage
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import torch
import os
import sys
import random
import numpy as np
# Add the project root to Python path BEFORE any other imports
project_root = os.getcwd()
sys.path.append(project_root)


# Import modules from our project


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


def set_gpu(gpu_id):
    """
    Initializes and returns the correct torch.device.
    It checks for CUDA, then MPS, and falls back to CPU.
    The gpu_id is used to select a specific CUDA device.
    """
    # 1. Check for CUDA
    if hasattr(torch, 'cuda') and torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        print(f"Using CUDA device: {torch.cuda.get_device_name(gpu_id)}")
        return device
    # 2. Check for Apple's Metal Performance Shaders (MPS)
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS device")
        return device
    # 3. Fall back to CPU
    else:
        device = torch.device("cpu")
        print("Using CPU device")
        return device


# GPU ID for set_gpu
gpu_id = 0  # This can be set based on environment, but set_gpu will manage it

# --- Visualization Function ---


def visualize_target_predictions(image, gt_heatmaps, pred_heatmaps, image_name, save_dir,
                                 num_samples=5, radius=11.5):
    """
    Create 3 plots for each target image: original with GT labels, predicted positive heatmap, predicted negative heatmap.

    Args:
        image: Image tensor (C, H, W)
        gt_heatmaps: Ground truth heatmaps tensor (3, H, W) - [positive, negative, unknown]
        pred_heatmaps: Predicted heatmaps tensor (3, H, W) - [positive, negative, unknown]
        image_name: Name of the image file
        save_dir: Directory to save visualizations
        num_samples: Number of samples to visualize (default: 5)
        radius: Radius for coordinate extraction
    """
    # Create visualization directory
    vis_dir = os.path.join(save_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    # Convert tensors to numpy arrays
    if isinstance(image, torch.Tensor):
        img_np = image.detach().cpu().numpy().transpose(1, 2, 0)  # (H, W, C)
    else:
        img_np = image.transpose(1, 2, 0) if image.shape[0] == 3 else image

    if isinstance(gt_heatmaps, torch.Tensor):
        gt_np = gt_heatmaps.detach().cpu().numpy()
    else:
        gt_np = gt_heatmaps

    if isinstance(pred_heatmaps, torch.Tensor):
        pred_np = pred_heatmaps.detach().cpu().numpy()
    else:
        pred_np = pred_heatmaps
    # Extract ground truth coordinates
    gt_pos_coords = extract_coordinates_from_heatmap_mps(
        gt_np[0], threshold=0.3, min_distance=radius, is_positive=True)
    gt_neg_coords = extract_coordinates_from_heatmap_mps(
        gt_np[1], threshold=0.3, min_distance=radius, is_positive=False)

    # Create the 3-plot visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: Original image with ground truth labels
    axes[0].imshow(img_np)
    axes[0].set_title(
        f'Original Image with GT Labels\n{image_name}', fontsize=12)
    axes[0].axis('off')

    # Plot ground truth coordinates
    if len(gt_pos_coords) > 0:
        axes[0].plot(gt_pos_coords[:, 0], gt_pos_coords[:, 1], 'ro',
                     markersize=8, alpha=0.8, label=f'Positive GT ({len(gt_pos_coords)})')
    if len(gt_neg_coords) > 0:
        axes[0].plot(gt_neg_coords[:, 0], gt_neg_coords[:, 1], 'go',
                     markersize=8, alpha=0.8, label=f'Negative GT ({len(gt_neg_coords)})')

    if len(gt_pos_coords) > 0 or len(gt_neg_coords) > 0:
        axes[0].legend(loc='upper right', fontsize=10)

    # Plot 2: Predicted positive heatmap - FIXED 0-1 RANGE
    pos_heatmap = axes[1].imshow(
        pred_np[0], cmap='hot', alpha=0.8, vmin=0, vmax=pred_np[0].max())
    axes[1].set_title(
        f'Predicted Positive Heatmap\nRange: [{pred_np[0].min():.3f}, {pred_np[0].max():.3f}]', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(pos_heatmap, ax=axes[1], shrink=0.8)

    # Plot 3: Predicted negative heatmap - FIXED 0-1 RANGE
    neg_heatmap = axes[2].imshow(
        pred_np[1], cmap='cool', alpha=0.8, vmin=0, vmax=pred_np[0].max())
    axes[2].set_title(
        f'Predicted Negative Heatmap\nRange: [{pred_np[1].min():.3f}, {pred_np[1].max():.3f}]', fontsize=12)
    axes[2].axis('off')
    plt.colorbar(neg_heatmap, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    # Save the visualization
    base_name = os.path.splitext(image_name)[0]
    filename = os.path.join(vis_dir, f'{base_name}_predictions.png')
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"Saved visualization: {filename}")

    # Return statistics for logging
    stats = {
        'image_name': image_name,
        'gt_positive_count': len(gt_pos_coords),
        'gt_negative_count': len(gt_neg_coords),
        'pred_positive_max': pred_np[0].max(),
        'pred_negative_max': pred_np[1].max(),
        'pred_positive_min': pred_np[0].min(),
        'pred_negative_min': pred_np[1].min()
    }

    return stats


# --- Helper functions for validation (adapted from your script) ---

def extract_coordinates_from_heatmap_mps(heatmap, threshold=0.5, min_distance=12.5,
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
        actual_min_distance = min_distance * 1.0

    # Apply non-maximum suppression
    while potential_points:
        # Add highest-value point
        x, y, val = potential_points.pop(0)
        coords.append((x, y))

        # Remove nearby points
        potential_points = [p for p in potential_points
                            if (p[0] - x)**2 + (p[1] - y)**2 > actual_min_distance**2]

    return np.array(coords)


def compute_paper_metrics_duplicate(pred_coords, gt_coords, radius=11.5):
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
        radius: Maximum distance allowed for a match (default: 21 pixels)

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

# --- Main script ---


def main(num_iterations_1=200, num_iterations_2=200):
    # --- 1. Setup ---
    device = set_gpu(gpu_id)
    output_dir = "openset_output/step_2"
    os.makedirs(output_dir, exist_ok=True)

    # Paths to data and models
    source_root = 'BCData/images/train'
    target_root = 'NETData/NETUF/train'
    target_val_root = 'NETData/NETUF/validation'  # <-- New
    target_test_root = 'NETData/NETUF/test'  # <-- ADD THIS LINE
    source_anno_root = 'BCData/annotations'
    models_dir = 'openset_output/step_1'

    # Get file lists
    source_files = [f for f in os.listdir(source_root) if f.endswith('.png')]
    target_files = [f for f in os.listdir(target_root) if f.endswith('.png')]
    target_val_files = [f for f in os.listdir(
        target_val_root) if f.endswith('.png')]  # <--
    target_test_files = [f for f in os.listdir(
        target_test_root) if f.endswith('.png')]  # <-- ADD THIS LINE

    # Hyperparameters
    batch_size = 4
    crop_size = (500, 500)
    lr = 1e-4
    validation_interval = 100  # <-- New: Evaluate every 100 iterations
    num_visualization_samples = 5  # Number of target images to visualize

    # --- 2. Data Loading ---
    print("Setting up data loaders...")

    # Create datasets using the new helper function
    source_dataset, target_dataset, combined_dataset = create_domain_adaptation_datasets(
        source_root=source_root,
        target_root=target_root,
        source_files=source_files,
        target_files=target_files,
        source_anno_root=source_anno_root
    )

    # Validation dataset remains separate
    target_val_dataset = CellDataset(
        root_dir=target_val_root,
        file_list=target_val_files,
        domain='target',
        crop_size=crop_size,
        # Validation doesn't need annotations from source
        source_anno_root=None
    )

    # Test dataset
    target_test_dataset = CellDataset(
        root_dir=target_test_root,
        file_list=target_test_files,
        domain='target',
        crop_size=crop_size,
        source_anno_root=None
    )
    # Create a single loader for combined training data
    combined_loader = DataLoader(
        combined_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    # Validation loader remains
    target_val_loader = DataLoader(
        target_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Test loader
    target_test_loader = DataLoader(
        target_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Create a cycling iterator for the combined loader
    combined_iter = iter(combined_loader)

    print(f"Source samples: {len(source_dataset)}, Target samples: {len(target_dataset)}, Combined samples: {len(combined_dataset)}, Target Val samples: {len(target_val_dataset)}, Target Test samples: {len(target_test_dataset)}")

    # --- 3. Model Initialization and Loading ---
    print("Initializing models and loading weights from Step 1...")
    g_f = UnetEncoder().to(device)
    g_y = UnetDecoder(n_classes=3).to(device)
    g_b = FineSeparator(in_channels=512).to(device)
    g_d = PatchDiscriminator(in_channels=512).to(device)

    g_f.load_state_dict(torch.load(os.path.join(models_dir, 'g_f_step1.pth')))
    g_y.load_state_dict(torch.load(os.path.join(models_dir, 'g_y_step1.pth')))
    g_b.load_state_dict(torch.load(os.path.join(models_dir, 'g_b_step1.pth')))
    print("Weights loaded successfully.")

    # --- 4. Optimizers ---
    optimizer_f = optim.Adam(g_f.parameters(), lr=lr)
    optimizer_y = optim.Adam(g_y.parameters(), lr=lr)
    # Discriminator often has lower LR
    optimizer_d = optim.Adam(g_d.parameters(), lr=lr * 0.1)

    # --- Validation Setup ---
    best_weighted_f1 = 0.0
    best_model_state_f = None
    best_model_state_y = None
    history = {'train_loss': [], 'val_f1': [], 'iterations': []}

    # --- 5. Training Loop 1: Weighted Domain Adaptation ---
    print("\n--- Starting Training Phase 1: Weighted Domain Adaptation ---")

    # Initialize best model tracking
    best_val_f1 = 0.0
    best_g_f_state = None
    best_g_y_state = None

    g_f.train()
    g_y.train()
    g_d.train()
    g_b.eval()
    # Create progress bar for Phase 1
    pbar_phase1 = tqdm(total=num_iterations_1, desc="Phase 1", unit="iter")
    k = 0
    while k < num_iterations_1:
        # Fetch a batch from the combined iterator
        try:
            batch = next(combined_iter)
        except StopIteration:
            combined_iter = iter(combined_loader)
            batch = next(combined_iter)

        k += 1

        # Extract source and target data from the combined batch
        source_images = batch['source_img'].to(device)
        # The new loader provides the ground truth heatmaps for the source domain
        source_heatmaps = batch['source_heatmap'].to(device)
        target_images = batch['target_img'].to(device)

        with OptimizerManager([optimizer_f, optimizer_y, optimizer_d]):
            # --- Source Domain Forward Pass ---
            # Get features, segmentation, and domain prediction for the source images
            bottleneck_s, skip1_s, skip2_s = g_f(source_images)
            pred_heatmaps_y_s = g_y(bottleneck_s, skip1_s, skip2_s)
            domain_prob_s = g_d(bottleneck_s)

            # --- Target Domain Forward Pass ---
            # Get features, segmentation, and domain prediction for the target images
            bottleneck_t, skip1_t, skip2_t = g_f(target_images)
            pred_heatmaps_y_t = g_y(bottleneck_t, skip1_t, skip2_t)
            domain_prob_t = g_d(bottleneck_t)

            # --- Loss Calculation ---

            # 1. Source Classification Loss (L_cls_s)
            # This ensures the model still performs well on the source task.
            loss_cls_s = F.binary_cross_entropy(
                pred_heatmaps_y_s[:, :2, :, :], source_heatmaps)

            # 2. Weighted Adversarial/Domain Loss (L_d)
            # This is where your idea is implemented.

            # The source part of the loss is standard BCE, teaching G_d to predict 1 for source.
            loss_d_source = F.binary_cross_entropy(
                domain_prob_s, torch.ones_like(domain_prob_s))

            # The target part is weighted by the confidence from G_b.
            with torch.no_grad():
                # Get the "unknown-ness" score from G_b (w_j in your formula).
                # Shape: [B, 1, 320, 320]
                unknown_weights_t = g_b(bottleneck_t)

                # Downsample these weights to match the discriminator's output patch grid (e.g., 7x7).
                patch_weights_t = F.interpolate(
                    unknown_weights_t, size=domain_prob_t.shape[-2:], mode='bilinear', align_corners=False)

            # Calculate BCE loss for target, weighted by (1 - unknown-ness).
            # This tells G_d to focus more on the "known" areas of the target.
            loss_d_target = F.binary_cross_entropy(
                domain_prob_t,
                torch.zeros_like(domain_prob_t),
                weight=(1.0 - patch_weights_t)  # Your (1 - w_j) term
            )

            # The final adversarial loss is the average of the source and weighted target losses.
            loss_d = 0.5 * (loss_d_source + loss_d_target)

            # 3. Weighted Entropy Loss (L_e) on Target
            # This encourages confident (low-entropy) predictions on the "known" parts of the target domain.
            with torch.no_grad():
                known_weights_t = 1.0 - g_b(bottleneck_t)
            loss_e = weighted_pixel_wise_entropy(
                pred_heatmaps_y_t[:, :2, :, :], known_weights_t)

            # --- Total Combined Loss ---
            # The GRL inside G_d will automatically handle flipping the gradients for G_f.
            # Lambda for entropy loss is typically small (e.g., 0.01 as in the paper).
            lambda_d = 1  # Increase from 1.0
            total_loss = loss_cls_s + (lambda_d * loss_d) + (0.01 * loss_e)
            total_loss.backward()
        # Update progress bar
        pbar_phase1.set_postfix({'Loss': f'{total_loss.item():.4f}'})
        pbar_phase1.update(1)

        if k % 20 == 0:  # Log progress periodically
            print(
                f"Phase 1 - Iter {k}/{num_iterations_1} | Loss: {total_loss.item():.4f}")
    pbar_phase1.close()

    # --- 6. Training Loop 2: Eliminating Unknowns ---
    print("\n--- Starting Training Phase 2: Eliminating Unknown Samples ---")

    # Models are already in train mode from the validation step
    g_f.train()
    g_y.train()
    g_d.train()
    g_b.eval()
    # Create progress bar for Phase 2
    pbar_phase2 = tqdm(total=num_iterations_2, desc="Phase 2", unit="iter")
    k_phase2 = 0
    while k_phase2 < num_iterations_2:
        k += 1  # Continue global iteration count for history
        k_phase2 += 1

        # Fetch a batch from the combined iterator (reinit combined_iter at loop start)
        try:
            batch = next(combined_iter)
        except StopIteration:
            combined_iter = iter(combined_loader)
            batch = next(combined_iter)

        # Extract source and target data from the combined batch
        source_images = batch['source_img'].to(device)
        source_heatmaps = batch['source_heatmap'].to(device)
        target_images = batch['target_img'].to(device)

        with OptimizerManager([optimizer_f, optimizer_y, optimizer_d]):
            # --- Forward Passes (Source and Target) ---
            # This part remains the same.
            bottleneck_s, skip1_s, skip2_s = g_f(source_images)
            pred_heatmaps_y_s = g_y(bottleneck_s, skip1_s, skip2_s)
            domain_prob_s = g_d(bottleneck_s)

            bottleneck_t, skip1_t, skip2_t = g_f(target_images)
            pred_heatmaps_y_t = g_y(bottleneck_t, skip1_t, skip2_t)
            domain_prob_t = g_d(bottleneck_t)

            # --- Loss Calculation for Phase 2 ---

            # 1. Source Classification Loss (L_cls^s)
            # Ensures the model still performs well on the source domain.
            loss_cls_s = F.binary_cross_entropy(
                pred_heatmaps_y_s[:, :2, :, :], source_heatmaps)

            # All `no_grad` operations are grouped here for clarity.
            with torch.no_grad():
                # Get the "unknown-ness" score (w_j) from G_b.
                unknown_weights_t = g_b(bottleneck_t)

                # Create weights for the adversarial loss by downsampling to the 7x7 patch grid.
                patch_weights_t = F.interpolate(
                    unknown_weights_t, size=domain_prob_t.shape[-2:], mode='bilinear', align_corners=False)

                # Create a binary mask for the new target classification loss (L_cls^t).
                unknown_mask = (unknown_weights_t > 0.7).float()

            # 2. Weighted Adversarial Loss (L_d)
            # This implements the weighting scheme from your formula correctly.
            loss_d_source = F.binary_cross_entropy(
                domain_prob_s, torch.ones_like(domain_prob_s))
            loss_d_target = F.binary_cross_entropy(
                domain_prob_t,
                torch.zeros_like(domain_prob_t),
                weight=(1.0 - patch_weights_t)  # Weight by "known-ness"
            )
            # Average the two loss components for stability.
            loss_d = 0.5 * (loss_d_source + loss_d_target)

            # 3. Weighted Entropy Loss (L_e)
            # Encourages confident predictions on the "known" areas of the target domain.
            known_weights_t = 1.0 - unknown_weights_t
            loss_e = weighted_pixel_wise_entropy(
                pred_heatmaps_y_t[:, :2, :, :], known_weights_t)

            # 4. Target Pseudo-Label Loss (L_cls^t)
            # This is the key addition for Phase 2.
            # unknown_preds is now a [B, 1, 320, 320] tensor containing only the model's "unknown-ness" predictions for the target images.
            unknown_preds = pred_heatmaps_y_t[:, 2:3, :, :]

            # Calculate BCE loss only on the pixels we are confident are "unknown."
            # This is normalized by the number of masked pixels to be a true average.
            loss_cls_t_sum = F.binary_cross_entropy(
                unknown_preds * unknown_mask,
                torch.ones_like(unknown_preds) * unknown_mask,
                reduction='sum'
            )
            num_unknown_pixels = unknown_mask.sum().clamp_min(1.0)  # Avoids division by zero
            loss_cls_t = loss_cls_t_sum / num_unknown_pixels

            # --- Total Combined Loss for Phase 2 ---
            # The lambda values control the influence of each loss component.
            lambda_e = 0.1   # As you had
            lambda_t = 0.3   # As you had
            loss_d = 1
            total_loss = loss_cls_s + loss_d + \
                (lambda_e * loss_e) + (lambda_t * loss_cls_t)
            total_loss.backward()
        pbar_phase2.set_postfix({'Loss': f'{total_loss.item():.4f}'})
        pbar_phase2.update(1)
        if k_phase2 % 100 == 0:  # Log progress periodically
            print(
                f"Phase 2 - Iter {k_phase2}/{num_iterations_2} | Loss: {total_loss.item():.4f}")
    pbar_phase2.close()
    # --- 7. Final Validation with Visualization ---
    print("\n--- Training Complete. Starting Final Validation with Visualization... ---")

    g_f.eval()
    g_y.eval()

    def evaluate_and_visualize_dataset(loader, dataset_files, dataset_name, num_samples=10, num_crops=5):
        """Evaluate and visualize a dataset using mean of multiple random crops"""
        print(
            f"\n--- Evaluating {dataset_name} Dataset (Mean of {num_crops} crops) ---")

        # For mean evaluation, we need to recreate dataset with multiple crops per image
        from da_data_gpu import CellDataset

        # Create new dataset for multi-crop evaluation
        if dataset_name.lower() == "train":
            eval_dataset = CellDataset(
                target_root, target_files, domain='target', crop_size=crop_size, source_anno_root=None)
        elif dataset_name.lower() == "validation":
            eval_dataset = CellDataset(target_val_root, target_val_files,
                                       domain='target', crop_size=crop_size, source_anno_root=None)
        else:  # test
            eval_dataset = CellDataset(target_test_root, target_test_files,
                                       domain='target', crop_size=crop_size, source_anno_root=None)

        # Store F1 scores for each crop to calculate mean
        crop_f1_scores = []
        visualization_stats = []

        for crop_idx in range(num_crops):
            print(f"Evaluating crop {crop_idx + 1}/{num_crops}...")

            # Create new loader for this crop iteration
            eval_loader = DataLoader(
                eval_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

            all_pos_preds, all_neg_preds, all_pos_gt, all_neg_gt = [], [], [], []

            with torch.no_grad():
                for batch_idx, (images, heatmaps) in enumerate(tqdm(eval_loader, desc=f"Crop {crop_idx+1}")):
                    images = images.to(device)
                    bottleneck, skip1, skip2 = g_f(images)
                    pred_heatmaps = g_y(bottleneck, skip1, skip2)

                    for i in range(pred_heatmaps.shape[0]):
                        # Get image name for this sample
                        if batch_idx * batch_size + i < len(dataset_files):
                            image_name = dataset_files[batch_idx *
                                                       batch_size + i]
                        else:
                            image_name = f"{dataset_name.lower()}_sample_{batch_idx}_{i}.png"

                        # Extract predictions and ground truth
                        all_pos_preds.append(extract_coordinates_from_heatmap_mps(
                            pred_heatmaps[i, 0], is_positive=True))
                        all_neg_preds.append(extract_coordinates_from_heatmap_mps(
                            pred_heatmaps[i, 1], is_positive=False))

                        all_pos_gt.append(extract_coordinates_from_heatmap_mps(
                            heatmaps[i, 0], threshold=0.9))
                        all_neg_gt.append(extract_coordinates_from_heatmap_mps(
                            heatmaps[i, 1], threshold=0.9))

                        # Create visualizations only for the first crop and first num_samples
                        if crop_idx == 0 and len(visualization_stats) < num_samples:
                            # Create dataset-specific subdirectory
                            dataset_output_dir = os.path.join(
                                output_dir, f'visualizations_{dataset_name.lower()}')
                            os.makedirs(dataset_output_dir, exist_ok=True)

                            stats = visualize_target_predictions(
                                image=images[i],
                                gt_heatmaps=heatmaps[i],
                                pred_heatmaps=pred_heatmaps[i],
                                image_name=image_name,
                                save_dir=dataset_output_dir,
                                num_samples=num_samples,
                                radius=15
                            )
                            visualization_stats.append(stats)

            # Calculate metrics for this crop
            metrics = evaluate_dataset_metrics(
                all_pos_preds, all_neg_preds, all_pos_gt, all_neg_gt, radius=11.5)

            crop_f1_scores.append(metrics['weighted']['f1'])

        # Calculate mean F1 across all crops
        mean_weighted_f1 = np.mean(crop_f1_scores)
        std_weighted_f1 = np.std(crop_f1_scores)

        # Print detailed results
        print(f"\n--- {dataset_name} Results (Mean of {num_crops} crops) ---")
        print(
            f"Individual crop F1 scores: {[f'{f1:.4f}' for f1 in crop_f1_scores]}")
        print(
            f"Mean Weighted F1: {mean_weighted_f1:.4f} ± {std_weighted_f1:.4f}")

        return mean_weighted_f1

    # Evaluate all three datasets
    best_val_f1 = 0.0

    # 1. Target Train (first 10)
    train_f1 = evaluate_and_visualize_dataset(
        DataLoader(target_dataset, batch_size=batch_size,
                   shuffle=False, num_workers=0),
        target_files, "Train", num_samples=10
    )

    # 2. Target Validation (first 10)
    val_f1 = evaluate_and_visualize_dataset(
        target_val_loader, target_val_files, "Validation", num_samples=10
    )

    # 3. Target Test (first 10)
    test_f1 = evaluate_and_visualize_dataset(
        target_test_loader, target_test_files, "Test", num_samples=10
    )

    # Summary
    print("\n" + "="*60)
    print("                    FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"Target Train F1:      {train_f1:.4f}")
    print(f"Target Validation F1: {val_f1:.4f}")
    print(f"Target Test F1:       {test_f1:.4f}")
    print("="*60)
    print("Visualizations saved in:")
    print(f"  Train:      {os.path.join(output_dir, 'visualizations_train')}")
    print(
        f"  Validation: {os.path.join(output_dir, 'visualizations_validation')}")
    print(f"  Test:       {os.path.join(output_dir, 'visualizations_test')}")

    results_filepath = os.path.join(output_dir, 'final_results_summary.txt')
    with open(results_filepath, 'w') as f:
        f.write("="*80 + "\n")
        f.write("                    FINAL RESULTS SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"Target Train F1:      {train_f1:.4f}\n")
        f.write(f"Target Validation F1: {val_f1:.4f}\n")
        f.write(f"Target Test F1:       {test_f1:.4f}\n")
        f.write("="*80 + "\n")
        f.write("Visualizations saved in:\n")
        f.write(
            f"  Train:      {os.path.join(output_dir, 'visualizations_train')}\n")
        f.write(
            f"  Validation: {os.path.join(output_dir, 'visualizations_validation')}\n")
        f.write(
            f"  Test:       {os.path.join(output_dir, 'visualizations_test')}\n")
        f.write("="*80 + "\n")
        f.write("Detailed metrics will be printed to console during evaluation.\n")

    print(f"\nSummary also saved to file: {results_filepath}")

    # --- 8. Save Best Models ---
    print(f"\nSaving final models...")
    torch.save(g_f.state_dict(), os.path.join(output_dir, 'g_f_final.pth'))
    torch.save(g_y.state_dict(), os.path.join(output_dir, 'g_y_final.pth'))
    print("Final models saved successfully.")


if __name__ == '__main__':
    # ==> ADD THIS LINE AT THE TOP <==
    set_seed(94569)  # You can use any integer here

    main(num_iterations_1=10000, num_iterations_2=10000)
