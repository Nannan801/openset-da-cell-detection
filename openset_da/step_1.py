import os
import sys
import multiprocessing
import torch
from tqdm import tqdm  # Add tqdm import
import random          # <--- ADD THIS IMPORT
import numpy as np     # <--- ADD THIS IMPORT


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# CRITICAL FIX: Set multiprocessing method BEFORE any other imports
if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)

# Clean up any existing multiprocessing resources
def cleanup_multiprocessing():
    """Clean up any lingering multiprocessing resources"""
    try:
        # Force cleanup of any existing multiprocessing temp directories
        import tempfile
        import shutil
        import glob
        
        # Find and clean up multiprocessing temp directories
        temp_dirs = glob.glob('/tmp/pymp-*') + glob.glob('/projects/nwang1@xsede.org/code-server/tmp/pymp-*')
        for temp_dir in temp_dirs:
            try:
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    print(f"Cleaned up temp directory: {temp_dir}")
            except:
                pass
        # Force garbage collection
        import gc
        gc.collect()
        
    except Exception as e:
        print(f"Cleanup warning (non-critical): {e}")

# Run cleanup before starting
cleanup_multiprocessing()

# Add the project root to Python path BEFORE any other imports
project_root = os.getcwd()
sys.path.append(project_root)
print(sys.path)



import os
import sys
# Add the project root to Python path BEFORE any other imports
project_root = project_root = os.getcwd()
sys.path.append(project_root)
print(sys.path)

from da_data_gpu import CellDataset, DomainAdaptationDataset, create_domain_adaptation_datasets
from da_utilities import OptimizerManager, pixel_wise_bce, set_gpu
from da_networks import UnetEncoder, UnetDecoder, CoarseSeparator, FineSeparator
import torch
import torch.optim as optim
from torch.utils.data import DataLoader


# Import modules from our project

# ======================================================================================================================
# Parameters
# ======================================================================================================================
# Paths to your data
source_root = 'BCData/images/train'
target_root = 'NETData/NETUF/train'
source_anno_root = 'BCData/annotations'

# Hyperparameters
batch_size = 4
crop_size = (500, 500)
lr = 1e-4

# Model names for saving
model_name_f = 'my_separator_f_no_gan.pth'
model_name_c = 'my_separator_c_no_gan.pth'
model_name_d = 'my_separator_d_no_gan.pth'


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


def load_pretrained_weights(g_f, g_y, path):
    """Loads pre-trained weights from the source-only model."""
    if not os.path.exists(path):
        print(
            f"Warning: Pre-trained model not found at {path}. Starting from scratch.")
        return

    print(f"Loading pre-trained weights from {path}")
    # Loads the entire state dict from the pre-trained model (model_best_F1.pth)
    source_model_state_dict = torch.load(
        path, map_location=lambda storage, loc: storage)

    # Create new state dicts for our models
    g_f_state_dict = g_f.state_dict()
    g_y_state_dict = g_y.state_dict()

    # Load encoder weights
    for name, param in source_model_state_dict.items():
        if name in g_f_state_dict:
            g_f_state_dict[name].copy_(param)

    # Load decoder weights (except for the final layer)
    for name, param in source_model_state_dict.items():
        if name in g_y_state_dict and 'final.weight' not in name and 'final.bias' not in name:
            g_y_state_dict[name].copy_(param)

    g_f.load_state_dict(g_f_state_dict)
    g_y.load_state_dict(g_y_state_dict)
    print("Successfully loaded weights for G_f and G_y (except for G_y's final layer).")

def main(num_iterations_1=10000,num_iterations_2=10000):
    # ==================================================================================================================
    # General setup
    # ==================================================================================================================
    # Set the GPU and the device
    # Set multiprocessing sharing strategy to avoid file conflicts

    set_seed(2025)
    torch.multiprocessing.set_sharing_strategy('file_system')
    device = set_gpu(gpu_id)

    # Paths to your data
    source_root = 'BCData/images/train'
    target_root = 'NETData/NETUF/train'
    source_anno_root = 'BCData/annotations'

    # Get file lists
    source_files = [f for f in os.listdir(source_root) if f.endswith('.png')]
    target_files = [f for f in os.listdir(target_root) if f.endswith('.png')]

    # Hyperparameters
    batch_size = 4
    crop_size = (320, 320)
    lr = 1e-4

    # --- 2. Data Loading ---
    print("Setting up data loaders...")

    # Create datasets using the helper function
    source_dataset, target_dataset, combined_dataset = create_domain_adaptation_datasets(
        source_root=source_root,
        target_root=target_root,
        source_files=source_files,
        target_files=target_files,
        source_anno_root=source_anno_root
    )

    # Use combined dataset that automatically handles source-target pairing
    combined_loader = DataLoader(
    combined_dataset, 
    batch_size=batch_size, 
    shuffle=True, 
    num_workers=0,  # CHANGE THIS FROM 4 TO 0
    pin_memory=False,
    drop_last=True)

    print(
        f"Source samples: {len(source_dataset)}, Target samples: {len(target_dataset)}, Combined samples: {len(combined_dataset)}")

    # --- 3. Model Initialization ---
    print("Initializing models...")
    g_f = UnetEncoder().to(device)
    g_y = UnetDecoder(n_classes=3).to(device)  # G_y always has 3 outputs
    g_c = CoarseSeparator(in_channels=512, num_classes=2).to(device)
    g_b = FineSeparator(in_channels=512).to(device)

    # Load pre-trained weights from your source-only model
    pretrained_path = 'baseline_output/intermidiate_best_model.pth'
    load_pretrained_weights(g_f, g_y, pretrained_path)

    # --- 4. Optimizers ---
    optimizer_f = optim.Adam(g_f.parameters(), lr=lr)
    optimizer_y = optim.Adam(g_y.parameters(), lr=lr)
    optimizer_c = optim.Adam(g_c.parameters(), lr=lr)
    optimizer_b = optim.Adam(g_b.parameters(), lr=lr)

    # --- 5. Training Loop 1: Train G_f, G_y, G_c ---
    print("\n--- Starting Training Phase 1: Separating Known Classes ---")

    g_f.train()
    g_y.train()
    g_c.train()
    g_b.eval()  # G_b is not trained here

    combined_iter = iter(combined_loader)
# Create progress bar for Phase 1
    pbar_phase1 = tqdm(total=num_iterations_1, desc="Phase 1", unit="iter",bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}')
    # Enable GPU optimizations
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    k=0
    while k < num_iterations_1:
        try:
            batch = next(combined_iter)
        except StopIteration:
            combined_iter = iter(combined_loader)
            batch = next(combined_iter)
            
        k += 1

        # CHANGE 6: Add non_blocking transfer for faster GPU loading
        source_images = batch['source_img'].to(device, non_blocking=True)
        source_heatmaps = batch['source_heatmap'].to(device, non_blocking=True)

        with OptimizerManager([optimizer_f, optimizer_y, optimizer_c]):
            # Forward pass through G_f and G_y
            bottleneck, skip1, skip2 = g_f(source_images)
            pred_heatmaps_y = g_y(bottleneck, skip1, skip2)

            # Forward pass through G_c
            pred_heatmaps_c = g_c(bottleneck)

            # Loss calculation
            # L_cls^s: Classification loss on source data (first 2 channels)
            loss_cls_s = pixel_wise_bce(
                pred_heatmaps_y[:, :2, :, :], source_heatmaps)

            # L_s: Coarse separation loss on source data
            loss_s = pixel_wise_bce(pred_heatmaps_c, source_heatmaps)

            total_loss_1 = loss_cls_s + loss_s
            total_loss_1.backward()

        # Update progress bar with loss information
        pbar_phase1.set_postfix({
            'Total': f'{total_loss_1.item():.4f}',
            'L_cls': f'{loss_cls_s.item():.4f}',
            'L_s': f'{loss_s.item():.4f}'
        })
        pbar_phase1.update(1)

        # Optional: Still print every 20 iterations for detailed logging
        if k % 20 == 0:
            tqdm.write(f"Iter {k}/{num_iterations_1} | Loss_1: {total_loss_1.item():.4f} (L_cls^s: {loss_cls_s.item():.4f}, L_s: {loss_s.item():.4f})")

    pbar_phase1.close()
    print("--- Finished Training Phase 1 ---")

    # --- 6. Training Loop 2: Train G_f, G_y, G_c, G_b ---
    print("\n--- Starting Training Phase 2: Training All Models with Pseudo-Labels ---")

    g_f.train()
    g_y.train()
    g_c.train()
    g_b.train()

    # Re-initialize iterator for Phase 2
    combined_iter = iter(combined_loader)

    k = 0
    
    # Create progress bar for Phase 2
    pbar_phase2 = tqdm(total=num_iterations_2, 
                       desc="Phase 2", 
                       unit="iter",
                       bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}')
    
    while k < num_iterations_2:
        try:
            batch = next(combined_iter)
        except StopIteration:
            combined_iter = iter(combined_loader)
            batch = next(combined_iter)

        k += 1

        # CHANGE 7: Add non_blocking transfer for Phase 2 as well
        source_images = batch['source_img'].to(device, non_blocking=True)
        source_heatmaps = batch['source_heatmap'].to(device, non_blocking=True)
        target_images = batch['target_img'].to(device, non_blocking=True)

        with OptimizerManager([optimizer_f, optimizer_y, optimizer_c, optimizer_b]):
            # --- Source Domain Forward Pass ---
            bottleneck_s, skip1_s, skip2_s = g_f(source_images)
            pred_heatmaps_y = g_y(bottleneck_s, skip1_s, skip2_s)
            pred_heatmaps_c_s = g_c(bottleneck_s)

            # L_cls^s and L_s from source data
            loss_cls_s = pixel_wise_bce(
                pred_heatmaps_y[:, :2, :, :], source_heatmaps)
            loss_s = pixel_wise_bce(pred_heatmaps_c_s, source_heatmaps)

            # --- Target Domain Forward Pass ---
            bottleneck_t, _, _ = g_f(target_images) # dim: [B, 512, 80, 80]
            pred_heatmaps_c_t = g_c(bottleneck_t)  # For pseudo-labeling, dim: [B, 2, 320, 320]
            pred_heatmap_b_t = g_b(bottleneck_t)  # For L_b loss, dim: [B, 1, 320, 320]

            # Create pseudo-labels using G_c's output, no gradients for this path
            with torch.no_grad():
                # known_score is [Batch, 320, 320] with values representing confidence in known classes. 
                known_score = torch.sum(pred_heatmaps_c_t, dim=1)  
                pseudo_known_mask = (known_score > 0.7).float()
                pseudo_unknown_mask = (known_score < 0.3).float()

            # Calculate L_b loss using G_b's output
            # This loss will flow back to G_b and G_f (through bottleneck_t)
            # Before: [4, 1, 320, 320] → After: [4, 320, 320]
            pred_heatmap_b_t = pred_heatmap_b_t.squeeze(1) 
            loss_b_known = pixel_wise_bce(
                # G_b's prediction (unknown-ness score)
                pred_heatmap_b_t * pseudo_known_mask,
                # Target = 0 (not unknown)
                torch.zeros_like(pred_heatmap_b_t) * pseudo_known_mask,
                reduction='sum')


            loss_b_unknown = pixel_wise_bce(
                # G_b's prediction (unknown-ness score)
                pred_heatmap_b_t * pseudo_unknown_mask,
                # Target = 1 (unknown)
                torch.ones_like(pred_heatmap_b_t) * pseudo_unknown_mask,
                reduction='sum')

            num_known_pixels = pseudo_known_mask.sum()
            num_unknown_pixels = pseudo_unknown_mask.sum()

            loss_b = torch.tensor(0.0).to(device)
            if num_known_pixels > 0:
                loss_b += loss_b_known / num_known_pixels
            if num_unknown_pixels > 0:
                loss_b += loss_b_unknown / num_unknown_pixels

            # --- Total Loss ---
            total_loss_2 = loss_cls_s + loss_s + loss_b
            total_loss_2.backward()

        # Update progress bar with loss information
        pbar_phase2.set_postfix({
            'Total': f'{total_loss_2.item():.4f}',
            'L_cls': f'{loss_cls_s.item():.4f}',
            'L_s': f'{loss_s.item():.4f}',
            'L_b': f'{loss_b.item():.4f}'
        })
        pbar_phase2.update(1)

        # Optional: Still print every 20 iterations for detailed logging
        if k % 20 == 0:
            tqdm.write(f"Iter {k}/{num_iterations_2} | Loss_2: {total_loss_2.item():.4f} (L_cls^s: {loss_cls_s.item():.4f}, L_s: {loss_s.item():.4f}, L_b: {loss_b.item():.4f})")

    pbar_phase2.close()
    print("--- Finished Training Phase 2 ---")

    # --- 7. Save Models ---
    print("\nSaving trained models...")
    os.makedirs('openset_output/step_1', exist_ok=True)
    torch.save(g_f.state_dict(), 'openset_output/step_1/g_f_step1.pth')
    torch.save(g_y.state_dict(), 'openset_output/step_1/g_y_step1.pth')
    torch.save(g_c.state_dict(), 'openset_output/step_1/g_c_step1.pth')
    torch.save(g_b.state_dict(), 'openset_output/step_1/g_b_step1.pth')
    print("Models from Step 1 saved successfully.")




if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    cleanup_multiprocessing()
    set_seed(94569)
    main(num_iterations_1=10000,num_iterations_2=10000)