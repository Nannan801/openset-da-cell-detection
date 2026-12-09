import torch
import torch.nn as nn
import numpy as np
import os
import torch.optim as optim
import torch.nn.functional as F


class OptimizerManager:
    """A context manager to handle multiple optimizers."""
    def __init__(self, optims):
        self.optims = optims

    def __enter__(self):
        for op in self.optims:
            op.zero_grad()

    def __exit__(self, exc_type, exc_val, exc_tb):
        for op in self.optims:
            op.step()

def pixel_wise_bce(preds, targets, reduction='mean'):
    """
    Calculates pixel-wise Binary Cross-Entropy loss for heatmaps.
    preds: (N, C, H, W) tensor of predicted probabilities.
    targets: (N, C, H, W) tensor of ground truth probabilities.
    """
    # Check if shapes match - error if they don't
    if preds.shape != targets.shape:
        print(f"ERROR: Shape mismatch detected!")
        print(f"Predictions shape: {preds.shape}")
        print(f"Targets shape: {targets.shape}")
        print("Stopping program due to shape mismatch.")
        raise ValueError(f"Shape mismatch: preds {preds.shape} vs targets {targets.shape}")

    # to avoid # -log(0.0) = -(-∞) = +∞
    # Any value in the preds tensor that is less than 1e-7 will be replaced with 1e-7
    # Any value in the preds tensor that is greater than 1 - 1e-7 will be replaced with 1 - 1e-7.
    preds = torch.clamp(preds, min=1e-7, max=1 - 1e-7)
    loss = - (targets * torch.log(preds) + (1 - targets) * torch.log(1 - preds))
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss

def weighted_pixel_wise_entropy(preds, weights, reduction='mean'):
    """
    Calculates pixel-wise entropy, weighted by a weight map.
    This is used for the L_e loss.
    preds: (N, C, H, W) tensor of predicted probabilities for known classes.
    weights: (N, 1, H, W) tensor of "known-ness" weights from G_b.
    """
    preds = torch.clamp(preds, min=1e-7, max=1 - 1e-7)
    entropy = - (preds * torch.log(preds)).sum(dim=1, keepdim=True) # Sum over class channels; entropy would be of size 1, H, W
    weighted_entropy = weights * entropy
    
    if reduction == 'mean':
        # Normalize by the sum of weights to get a proper weighted average
        return weighted_entropy.sum() / weights.sum()
    elif reduction == 'sum':
        return weighted_entropy.sum()
    return weighted_entropy

def aToBSheduler(step, A, B, gamma=10, max_iter=10000):
    """Scheduler for the GRL coefficient."""
    ans = A + (B - A) * (1 - np.exp(-gamma * step / max_iter)) / (1 - np.exp(-gamma))
    return float(ans)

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


gpu_id = 0
device = set_gpu(gpu_id)
