# Domain Adaptation Training Script
# Source: BCData (labeled positive/negative tumors)
# Target: NETData (unlabeled - no target labels used during training)
# Approach: Adversarial Domain Adaptation with shared feature extractor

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
import scipy.io as sio
import time
from tqdm import tqdm
from scipy import ndimage
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.autograd import Function



# Create a directory with the script name
output_dir = "closeset_output"
os.makedirs(output_dir, exist_ok=True)




# import numpy as np

# data = np.load("domain_adaptation_BCData_to_NETData/all_evaluation_results.npy", allow_pickle=True)
# print(type(data))
# print(data.shape if hasattr(data, "shape") else len(data))
# data





def is_mps_available():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

def is_mps_built():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_built()

# --------------------------------------------
# 0. Set Random Seed for Reproducibility
# --------------------------------------------
# seed = 42
# random.seed(seed)
# np.random.seed(seed)
# torch.manual_seed(seed)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
# print(f"Random seed set to {seed} for reproducible results")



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
# 1. Setup Device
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

# --------------------------------------------
# 2. Gradient Reversal Layer for Adversarial Training
# --------------------------------------------
class GradientReversalFunction(Function):
    """
    Gradient Reversal Layer for adversarial domain adaptation.
    During forward pass, it acts as identity.
    During backward pass, it reverses the gradient.
    """
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.lambda_
        return output, None

class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GradientReversalLayer, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)

# --------------------------------------------
# 3. Domain Adaptation Model Architecture
# --------------------------------------------
class DomainAdaptationModel(nn.Module):
    """
    Domain Adaptation Model with:
    1. Shared Feature Extractor (encoder part)
    2. Task Classifier (tumor detection decoder)
    3. Domain Discriminator (binary classifier for domain)
    
    Handles variable input sizes (320x320 for training, 500x500 for evaluation)
    """
    def __init__(self):
        super(DomainAdaptationModel, self).__init__()
        
        # Shared Feature Extractor (Encoder)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        # ASPP block for multi-scale features
        self.aspp_blocks = nn.ModuleList([
            nn.Conv2d(256, 256, kernel_size=3, padding=d, dilation=d)
            for d in [1, 3, 6, 9]
        ])
        
        # Task Classifier (Tumor Detection Decoder) - adaptive to input size
        self.decoder_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.decoder_bn1 = nn.BatchNorm2d(512)
        
        self.decoder_conv2 = nn.Conv2d(512+128, 128, kernel_size=3, padding=1)
        self.decoder_bn2 = nn.BatchNorm2d(128)
        
        self.decoder_conv3 = nn.Conv2d(128+64, 64, kernel_size=3, padding=1)
        self.decoder_bn3 = nn.BatchNorm2d(64)
        
        self.final_conv = nn.Conv2d(64, 2, kernel_size=1)  # 2 classes: positive, negative
        
        self.dropout = nn.Dropout2d(0.3)
        
        # Domain Discriminator
        self.gradient_reversal = GradientReversalLayer(lambda_=1.0)
        self.domain_discriminator = nn.Sequential(
            # Global average pooling to reduce spatial dimensions
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            
            # Fully connected layers
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            
            nn.Linear(128, 1),  # Binary classification: source vs target
            nn.Sigmoid()
        )
        
    def forward(self, x, alpha=1.0):
        # Encoder path with skip connections
        # First conv block
        x1 = F.relu(self.bn1(self.conv1(x)))  # [B, 64, H, W]
        skip1 = x1.clone()
        x1 = F.max_pool2d(x1, 2)  # [B, 64, H/2, W/2]
        x1 = self.dropout(x1)
        
        # Second conv block
        x2 = F.relu(self.bn2(self.conv2(x1)))  # [B, 128, H/2, W/2]
        skip2 = x2.clone()
        x2 = F.max_pool2d(x2, 2)  # [B, 128, H/4, W/4]
        x2 = self.dropout(x2)
        
        # Third conv block
        x3 = F.relu(self.bn3(self.conv3(x2)))  # [B, 256, H/4, W/4]
        
        # Apply ASPP for multi-scale features
        aspp_outputs = [F.relu(block(x3)) for block in self.aspp_blocks]
        aspp_out = torch.cat(aspp_outputs, dim=1)  # [B, 1024, H/4, W/4]
        
        # Combine original features with ASPP
        combined_features = torch.cat([x3, aspp_out[:, :256, :, :]], dim=1)  # [B, 512, H/4, W/4]
        
        # Decoder path with skip connections
        # First decoder block
        d1 = F.relu(self.decoder_bn1(self.decoder_conv1(combined_features)))  # [B, 512, H/4, W/4]
        
        # Upsample and concatenate with skip2
        d2 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # [B, 512, H/2, W/2]
        d2 = torch.cat([d2, skip2], dim=1)  # [B, 512+128, H/2, W/2]
        d2 = F.relu(self.decoder_bn2(self.decoder_conv2(d2)))  # [B, 128, H/2, W/2]
        d2 = self.dropout(d2)
        
        # Upsample and concatenate with skip1
        d3 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)  # [B, 128, H, W]
        d3 = torch.cat([d3, skip1], dim=1)  # [B, 128+64, H, W]
        d3 = F.relu(self.decoder_bn3(self.decoder_conv3(d3)))  # [B, 64, H, W]
        
        # Final classification layer
        task_output = torch.sigmoid(self.final_conv(d3))  # [B, 2, H, W]
        
        # Domain prediction (with gradient reversal)
        domain_features = self.gradient_reversal(combined_features)
        domain_output = self.domain_discriminator(domain_features)
        
        return task_output, domain_output
    
    def set_lambda(self, lambda_):
        """Set the lambda parameter for gradient reversal"""
        self.gradient_reversal.lambda_ = lambda_

# --------------------------------------------
# 4. Dataset Classes
# --------------------------------------------
class BCDataSourceDataset(Dataset):
    """Source domain dataset (BCData) with labels - resize 640x640 to 320x320"""
    def __init__(self, images_folder, data_split='train', num_images=None,
                 scaled_sigma=2.5, scaled_radius=7.5):
        self.device = device
        self.original_size = (640, 640)  # BCData original size
        self.target_size = (320, 320)   # Resize to this size
        self.scaled_sigma = scaled_sigma
        self.scaled_radius = scaled_radius
        
        # Scan for image paths
        if os.path.basename(images_folder) in ['train', 'validation', 'test']:
            full_path = images_folder
        else:
            full_path = os.path.join(images_folder, data_split)
            
        self.image_files = sorted([os.path.join(full_path, f)
                                   for f in os.listdir(full_path)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if num_images:
            self.image_files = self.image_files[:num_images]
            
        # Cache annotations
        self.cached_annotations = {}
        print(f"Caching {len(self.image_files)} BCData annotations for {data_split} split...")
        
        for img_path in tqdm(self.image_files):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            
            # Load positive coordinates
            pos_coords_img = []
            pos_path = f"BCData/annotations/{data_split}/positive/{base_name}.h5"
            if os.path.exists(pos_path):
                with h5py.File(pos_path, 'r') as gt_file:
                    pos_coords_img = np.asarray(gt_file['coordinates'])
                    if len(pos_coords_img) > 0:
                        # Scale coordinates from 640x640 to 320x320
                        pos_coords_img = pos_coords_img * (320 / 640)
                        
            # Load negative coordinates
            neg_coords_img = []
            neg_path = f"BCData/annotations/{data_split}/negative/{base_name}.h5"
            if os.path.exists(neg_path):
                with h5py.File(neg_path, 'r') as gt_file:
                    neg_coords_img = np.asarray(gt_file['coordinates'])
                    if len(neg_coords_img) > 0:
                        # Scale coordinates from 640x640 to 320x320
                        neg_coords_img = neg_coords_img * (320 / 640)
                        
            key = os.path.basename(img_path)
            self.cached_annotations[key] = (pos_coords_img, neg_coords_img)
    
    def __len__(self):
        return len(self.image_files)
    
    def _generate_gpu_heatmap(self, coords, image_shape, sigma, radius):
        """Generate heatmap on GPU"""
        H, W = image_shape
        
        if len(coords) == 0:
            return torch.zeros((H, W), dtype=torch.float32, device=self.device)
            
        coords_tensor = torch.as_tensor(coords, dtype=torch.float32, device=self.device)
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
        # Load image
        img_path = self.image_files[idx]
        key = os.path.basename(img_path)
        pos_coords, neg_coords = self.cached_annotations[key]
        
        # Process image - resize from 640x640 to 320x320
        img = Image.open(img_path).convert('RGB')
        img = img.resize(self.target_size, Image.LANCZOS)
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = img_array.transpose(2, 0, 1)
        img_tensor = torch.tensor(img_array, dtype=torch.float32, device=self.device)
        
        # Generate heatmaps on 320x320 grid
        pos_heat = self._generate_gpu_heatmap(pos_coords, self.target_size,
                                              self.scaled_sigma, self.scaled_radius)
        neg_heat = self._generate_gpu_heatmap(neg_coords, self.target_size,
                                              self.scaled_sigma, self.scaled_radius)
        
        target = torch.stack([pos_heat, neg_heat], dim=0)
        
        return img_tensor, target

class NETDataTargetDataset(Dataset):
    """Target domain dataset (NETData) without labels - random 320x320 crops from 500x500"""
    def __init__(self, images_folder, data_split='train', num_images=None,
                 crop_size=(320, 320), num_bcdata_images=803):
        self.device = device
        self.original_size = (500, 500)  # NETData original size
        self.crop_size = crop_size       # Random crop size
        self.num_bcdata_images = num_bcdata_images  # Number of BCData images for matching
        
        # Scan for image paths
        if os.path.basename(images_folder) in ['train', 'validation', 'test']:
            full_path = images_folder
        else:
            full_path = os.path.join(images_folder, data_split)
            
        self.image_files = sorted([os.path.join(full_path, f)
                                   for f in os.listdir(full_path)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        if num_images:
            self.image_files = self.image_files[:num_images]
            
        print(f"Loaded {len(self.image_files)} NETData images for {data_split} split (unlabeled)")
        print(f"Will generate random crops to match {num_bcdata_images} BCData images per epoch")
    
    def __len__(self):
        # Return the number of BCData images to ensure balanced batching
        return self.num_bcdata_images
    
    def __getitem__(self, idx):
        # Randomly sample a NETData image (allows repetition within epoch)
        img_idx = random.randint(0, len(self.image_files) - 1)
        img_path = self.image_files[img_idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img)
        
        # Generate random crop coordinates
        max_x = self.original_size[1] - self.crop_size[1]  # 500 - 320 = 180
        max_y = self.original_size[0] - self.crop_size[0]  # 500 - 320 = 180
        
        crop_x = random.randint(0, max_x)
        crop_y = random.randint(0, max_y)
        
        # Extract random crop
        cropped_img = img_array[crop_y:crop_y+self.crop_size[0],
                                crop_x:crop_x+self.crop_size[1]]
        
        # Convert to tensor
        img_array_norm = cropped_img.astype(np.float32) / 255.0
        img_array_norm = img_array_norm.transpose(2, 0, 1)
        img_tensor = torch.tensor(img_array_norm, dtype=torch.float32, device=self.device)
        
        return img_tensor

# --------------------------------------------
# 5. Loss Functions
# --------------------------------------------
class DomainAdaptationLoss(nn.Module):
    """Combined loss for domain adaptation"""
    def __init__(self, task_weight=1.0, domain_weight=1.0):
        super(DomainAdaptationLoss, self).__init__()
        self.task_weight = task_weight
        self.domain_weight = domain_weight
        self.task_loss = nn.MSELoss()
        self.domain_loss = nn.BCELoss()
    
    def forward(self, task_pred, task_target, domain_pred, domain_target):
        # Task loss (only for source domain)
        task_loss = self.task_loss(task_pred, task_target)
        
        # Domain loss (for both source and target)
        domain_loss = self.domain_loss(domain_pred, domain_target)
        
        total_loss = self.task_weight * task_loss + self.domain_weight * domain_loss
        
        return total_loss, task_loss, domain_loss

# --------------------------------------------
# 6. Training Function
# --------------------------------------------
def train_domain_adaptation_model(model, source_dataset, target_dataset, 
                                  num_epochs=1000, batch_size=4):
    """Train domain adaptation model"""
    
    # Create data loaders
    source_loader = DataLoader(source_dataset, batch_size=batch_size, 
                               shuffle=True, num_workers=0, pin_memory=False)
    target_loader = DataLoader(target_dataset, batch_size=batch_size,
                               shuffle=True, num_workers=0, pin_memory=False)
    
    # Loss function and optimizers
    criterion = DomainAdaptationLoss(task_weight=1.0, domain_weight=0.1)
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=10)
    
    model.train()
    model.to(device)
    
    print(f"Starting domain adaptation training on {device}...")
    start_time = time.time()
    
    # Training history
    train_losses = []
    task_losses = []
    domain_losses = []
    epochs_list = []
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 50
    
    try:
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # Adjust lambda for gradient reversal (gradually increase)
            lambda_p = 2.0 / (1.0 + np.exp(-10 * epoch / num_epochs)) - 1.0
            model.set_lambda(lambda_p)
            
            epoch_total_loss = 0.0
            epoch_task_loss = 0.0
            epoch_domain_loss = 0.0
            num_batches = 0
            
            # Create iterators
            source_iter = iter(source_loader)
            target_iter = iter(target_loader)
            
            # Training loop
            max_batches = max(len(source_loader), len(target_loader))
            progress_bar = tqdm(range(max_batches), desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch_idx in progress_bar:
                optimizer.zero_grad()
                
                total_loss = 0.0
                task_loss = 0.0
                domain_loss = 0.0
                
                # Process source batch
                try:
                    source_imgs, source_targets = next(source_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    source_imgs, source_targets = next(source_iter)
                
                # Forward pass on source
                source_task_pred, source_domain_pred = model(source_imgs)
                
                # Source domain labels (0 for source)
                source_domain_labels = torch.zeros(source_imgs.size(0), 1, device=device)
                
                # Calculate source losses
                source_loss, source_task_loss, source_domain_loss = criterion(
                    source_task_pred, source_targets,
                    source_domain_pred, source_domain_labels
                )
                
                total_loss += source_loss
                task_loss += source_task_loss
                domain_loss += source_domain_loss
                
                # Process target batch
                try:
                    target_imgs = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    target_imgs = next(target_iter)
                
                # Forward pass on target (no task labels)
                _, target_domain_pred = model(target_imgs)
                
                # Target domain labels (1 for target)
                target_domain_labels = torch.ones(target_imgs.size(0), 1, device=device)
                
                # Calculate target domain loss only
                target_domain_loss = criterion.domain_loss(target_domain_pred, target_domain_labels)
                target_domain_loss *= criterion.domain_weight
                
                total_loss += target_domain_loss
                domain_loss += target_domain_loss
                
                # Backward pass
                total_loss.backward()
                optimizer.step()
                
                # Update statistics
                epoch_total_loss += total_loss.item()
                epoch_task_loss += task_loss.item()
                epoch_domain_loss += domain_loss.item()
                num_batches += 1
                
                progress_bar.set_postfix({
                    'Total Loss': f'{total_loss.item():.4f}',
                    'Task Loss': f'{task_loss.item():.4f}',
                    'Domain Loss': f'{domain_loss.item():.4f}',
                    'Lambda': f'{lambda_p:.3f}'
                })
                
                # Clear cache periodically
                if batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
            
            # Calculate average losses
            avg_total_loss = epoch_total_loss / num_batches
            avg_task_loss = epoch_task_loss / num_batches
            avg_domain_loss = epoch_domain_loss / num_batches
            
            # Update learning rate
            scheduler.step(avg_total_loss)
            
            # Record training history
            train_losses.append(avg_total_loss)
            task_losses.append(avg_task_loss)
            domain_losses.append(avg_domain_loss)
            epochs_list.append(epoch)
            
            epoch_duration = time.time() - epoch_start_time
            print(f"Epoch {epoch+1}/{num_epochs} completed in {epoch_duration:.2f}s")
            print(f"Avg Total Loss: {avg_total_loss:.6f}, Task Loss: {avg_task_loss:.6f}, Domain Loss: {avg_domain_loss:.6f}")
            print(f"Lambda: {lambda_p:.3f}")
            
            # Save best model
            if avg_total_loss < best_loss:
                best_loss = avg_total_loss
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(output_dir, "best_domain_adaptation_model.pth"))
                print(f"New best model saved with loss: {best_loss:.6f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping after {epoch+1} epochs")
                    break
            
            # Save checkpoint every 50 epochs
            if (epoch + 1) % 50 == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_loss': best_loss,
                    'train_losses': train_losses,
                    'task_losses': task_losses,
                    'domain_losses': domain_losses,
                    'epochs_list': epochs_list
                }
                torch.save(checkpoint, os.path.join(output_dir, f"checkpoint_epoch_{epoch+1}.pth"))
                print(f"Checkpoint saved at epoch {epoch+1}")
    
    except RuntimeError as e:
        print(f"Error during training: {e}")
        torch.cuda.empty_cache()
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time/60:.2f} minutes")
    
    # Save final results
    np.save(os.path.join(output_dir, 'training_epochs.npy'), np.array(epochs_list))
    np.save(os.path.join(output_dir, 'train_losses.npy'), np.array(train_losses))
    np.save(os.path.join(output_dir, 'task_losses.npy'), np.array(task_losses))
    np.save(os.path.join(output_dir, 'domain_losses.npy'), np.array(domain_losses))
    
    # Create training plots
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(epochs_list, train_losses, 'b-', label='Total Loss')
    plt.title('Total Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs_list, task_losses, 'r-', label='Task Loss')
    plt.title('Task Loss (Source Only)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(epochs_list, domain_losses, 'g-', label='Domain Loss')
    plt.title('Domain Adversarial Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'domain_adaptation_training_curves.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Training plots saved!")
    return model

# --------------------------------------------
# 7. Main Execution
# --------------------------------------------
def main():
    print("="*60)
    print("DOMAIN ADAPTATION: BCData (Source) -> NETData (Target)")
    print("="*60)
    
    # Create source dataset (BCData with labels)
    print("Creating source dataset (BCData)...")
    source_dataset = BCDataSourceDataset(
        'BCData/images/train', 
        data_split='train', 
        num_images=803,  # Use all 803 BCData training images
        scaled_sigma=2.5, 
        scaled_radius=7.5
    )
    
    # Create target dataset (NETData without labels)
    print("Creating target dataset (NETData)...")
    target_dataset = NETDataTargetDataset(
        'NETData/NETUF/train',
        data_split='train',
        num_images=None,  # Use all NETData images
        crop_size=(320, 320),
        num_bcdata_images=len(source_dataset)  # Match BCData size for balanced training
    )
    
    print(f"Source dataset size: {len(source_dataset)}")
    print(f"Target dataset size: {len(target_dataset)}")
    
    # Initialize model
    model = DomainAdaptationModel()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Domain Adaptation Model initialized with {total_params:,} parameters")
    
    # Train model
    model = train_domain_adaptation_model(
        model, source_dataset, target_dataset,
        num_epochs=500, batch_size=4
    )
    
    print("\nDomain adaptation training completed!")
    print(f"Best model saved to: {os.path.join(output_dir, 'best_domain_adaptation_model.pth')}")
    
    return model

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    set_seed(93040)
    main()
    print("\nDomain adaptation script execution completed successfully!")