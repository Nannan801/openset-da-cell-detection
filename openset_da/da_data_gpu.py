import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import scipy.io
import h5py
import numpy as np
import torchvision.transforms.functional as TF
import random
import torch.nn.functional as F  # ADD THIS LINE - it was missing!


def draw_gaussian(heatmap, center, sigma=5.0):
    """
    PyTorch version that matches NumPy logic and dtype to ensure identical results.
    """
    device = heatmap.device
    dtype  = heatmap.dtype
    H, W = heatmap.shape
    x, y = center

    # Full-sized template in matching dtype
    y_grid, x_grid = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing='ij'
    )
    sigma_t = torch.as_tensor(sigma, device=device, dtype=dtype)
    dist_sq = (x_grid - dtype.type(x_grid.new_tensor(x)))**2 + (y_grid - dtype.type(y_grid.new_tensor(y)))**2
    full_gaussian_template = torch.exp(-dist_sq / (2 * sigma_t**2))

    # 3σ box with same int truncation as NumPy
    x_start, y_start = int(x - 3*sigma), int(y - 3*sigma)
    x_end,   y_end   = int(x + 3*sigma), int(y + 3*sigma)

    final_x_start, final_y_start = max(0, x_start), max(0, y_start)
    final_x_end,   final_y_end   = min(W, x_end),  min(H, y_end)

    if final_x_start < final_x_end and final_y_start < final_y_end:
        patch = full_gaussian_template[final_y_start:final_y_end, final_x_start:final_x_end]
        heatmap[final_y_start:final_y_end, final_x_start:final_x_end] = torch.maximum(
            heatmap[final_y_start:final_y_end, final_x_start:final_x_end], patch
        )
    return heatmap


def draw_gaussian_gpu(heatmap, center, sigma=5):
    """GPU-accelerated Gaussian drawing"""
    device = heatmap.device
    H, W = heatmap.shape
    x, y = center
    
    # Create coordinate grids on GPU
    y_grid, x_grid = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing='ij'
    )
    
    # Calculate distances and gaussian
    dist_sq = (x_grid - x)**2 + (y_grid - y)**2
    gaussian_patch = torch.exp(-dist_sq / (2 * sigma**2))
    
    # Use maximum to overlay
    return torch.maximum(heatmap, gaussian_patch)

# source_dataset = CellDataset(
#     root_dir=source_root, # 'BCData/images/train'
#     file_list=source_files,
#     domain='source',
#     crop_size=(320, 320),
#     source_anno_root=source_anno_root # 'BCData/annotations'
# )

# target_dataset = CellDataset(
#     root_dir=target_root,
#     file_list=target_files,
#     domain='target',
#     crop_size=(320, 320)
# )

class CellDataset(Dataset):
    """
    A unified dataset for loading cell images and annotations from two different domains.
    - Source (BCData): Loads annotations from .h5 files, resized to 320x320.
    - Target (NETData): Loads annotations from .mat files, random cropped to 320x320.
    """
    """GPU-optimized dataset with caching and batch processing"""
    
    def __init__(self, root_dir, file_list, domain='source', crop_size=(320, 320), source_anno_root='BCData/annotations'):
        self.root_dir = root_dir
        self.file_list = file_list
        self.domain = domain
        self.crop_size = crop_size
        self.source_anno_root = source_anno_root
        
        # OPTIMIZATION 1: Cache annotations in memory
        self._cache_annotations()
        
        # OPTIMIZATION 2: Pre-allocate tensors for common operations
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def _cache_annotations(self):
        """Cache all annotations in memory to avoid repeated file I/O"""
        print("Caching annotations in memory...")
        self.cached_annotations = {}
        
        for img_name in self.file_list:
            base_name = os.path.splitext(img_name)[0] # 'img001.png' → 'img001'
            
            if self.domain == 'source':
                pos_path = os.path.join(self.source_anno_root, 'train', 'positive', f"{base_name}.h5")
                neg_path = os.path.join(self.source_anno_root, 'train', 'negative', f"{base_name}.h5")
                
                pos_coords = []
                if os.path.exists(pos_path):
                    with h5py.File(pos_path, 'r') as gt_file:
                        pos_coords = np.asarray(gt_file['coordinates'])
                
                neg_coords = []
                if os.path.exists(neg_path):
                    with h5py.File(neg_path, 'r') as gt_file:
                        neg_coords = np.asarray(gt_file['coordinates'])
                
                self.cached_annotations[img_name] = {
                    'pos_coords': pos_coords,
                    'neg_coords': neg_coords
                }
                
            elif self.domain == 'target':
                mat_file = img_name.replace(".png", "_withcontour.mat")
                mat_path = os.path.join(self.root_dir, mat_file)
                
                centers = []
                labels = []
                if os.path.exists(mat_path):
                    data = scipy.io.loadmat(mat_path)
                    if 'Centers' in data and 'Labels' in data:
                        centers = data['Centers']
                        labels = data['Labels'][0]
                
                self.cached_annotations[img_name] = {
                    'centers': centers,
                    'labels': labels
                }
        
        print(f"Cached {len(self.cached_annotations)} annotations")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_name = self.file_list[idx]
        img_path = os.path.join(self.root_dir, img_name)
        
        # OPTIMIZATION 3: Load image directly as tensor
        image = Image.open(img_path).convert("RGB")
        image = TF.to_tensor(image)  # Convert to tensor immediately
        
        # Move to GPU for processing
        image = image.to(self.device)
        
        if self.domain == 'source':
            # OPTIMIZATION 4: Use cached annotations
            cached = self.cached_annotations[img_name]
            pos_coords = cached['pos_coords']
            neg_coords = cached['neg_coords']
            
            # Create heatmap on GPU
            _, h, w = image.shape
            heatmap = torch.zeros((2, h, w), device=self.device, dtype=torch.float32)
            
            # OPTIMIZATION 5: Batch process coordinates
            if len(pos_coords) > 0:
                for x, y in pos_coords:
                    heatmap[0] = draw_gaussian_gpu(heatmap[0], (x, y))
            if len(neg_coords) > 0:
                for x, y in neg_coords:
                    heatmap[1] = draw_gaussian_gpu(heatmap[1], (x, y))

            # OPTIMIZATION 6: GPU-based resize
            image = F.interpolate(image.unsqueeze(0), size=self.crop_size, mode='bilinear', align_corners=False).squeeze(0)
            heatmap = F.interpolate(heatmap.unsqueeze(0), size=self.crop_size, mode='bilinear', align_corners=False).squeeze(0)

        elif self.domain == 'target':
            cached = self.cached_annotations[img_name]
            centers = cached['centers']
            labels = cached['labels']
            
            _, h, w = image.shape
            heatmap = torch.zeros((3, h, w), device=self.device, dtype=torch.float32)
            
            if len(labels) > 0:
                label_map = {1: 0, 2: 1, 3: 2}
                for i in range(len(labels)):
                    label = labels[i]
                    if label in label_map:
                        channel_idx = label_map[label]
                        center_x, center_y = centers[0, i], centers[1, i]
                        heatmap[channel_idx] = draw_gaussian_gpu(heatmap[channel_idx], (center_x, center_y))

            # OPTIMIZATION 7: GPU-based random crop
            if h > self.crop_size[0] or w > self.crop_size[1]:
                # Random crop on GPU
                i = torch.randint(0, h - self.crop_size[0] + 1, (1,)).item()
                j = torch.randint(0, w - self.crop_size[1] + 1, (1,)).item()
                
                image = image[:, i:i+self.crop_size[0], j:j+self.crop_size[1]]
                heatmap = heatmap[:, i:i+self.crop_size[0], j:j+self.crop_size[1]]

        # Return tensors already on GPU
        return image, heatmap

    @staticmethod
    def get_random_crop_params(image_shape, crop_size):
        """Get parameters for a random crop."""
        _, h, w = image_shape
        th, tw = crop_size
        if w == tw and h == th:
            return 0, 0, h, w
        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw 


class DomainAdaptationDataset(Dataset):
    """
    Dataset that combines source and target domains for domain adaptation.
    Handles the imbalanced dataset issue (803 source vs 60 target) by cycling through target samples.
    Each sample contains one source image and one target image.
    """
    def __init__(self, source_dataset, target_dataset):
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.source_len = len(source_dataset)
        self.target_len = len(target_dataset)

    def __len__(self):
        return self.source_len


    def __getitem__(self, idx):
        # Get source sample
        source_img, source_heatmap = self.source_dataset[idx]

        # Get random target sample
        target_idx = random.randint(0, self.target_len - 1)
        target_img, target_heatmap = self.target_dataset[target_idx]

        return {
            'source_img': source_img,
            'source_heatmap': source_heatmap,
            'target_img': target_img,
            'target_heatmap': target_heatmap
        }


# source_dataset, target_dataset, combined_dataset = create_domain_adaptation_datasets(
#     source_root=source_root, # 'BCData/images/train'
#     target_root=target_root, # 'NETData/NETUF/train'
#     source_files=source_files,
#     target_files=target_files,
#     source_anno_root=source_anno_root #'BCData/annotations'
# )

def create_domain_adaptation_datasets(source_root, target_root, source_files, target_files, source_anno_root='BCData/annotations'):
    """
    Helper function to create source, target, and combined domain adaptation datasets.
    
    Args:
        source_root: Root directory for source images
        target_root: Root directory for target images  
        source_files: List of source image filenames (803 files)
        target_files: List of target image filenames (60 files)
        source_anno_root: Root directory for source annotations
    
    Returns:
        tuple: (source_dataset, target_dataset, combined_dataset)
    """
    source_dataset = CellDataset(
        root_dir=source_root, # 'BCData/images/train'
        file_list=source_files,
        domain='source',
        crop_size=(320, 320),
        source_anno_root=source_anno_root # 'BCData/annotations'
    )
    
    target_dataset = CellDataset(
        root_dir=target_root,  # 'NETData/NETUF/train'
        file_list=target_files,
        domain='target',
        crop_size=(320, 320)
    )
    
    combined_dataset = DomainAdaptationDataset(source_dataset, target_dataset)
    
    return source_dataset, target_dataset, combined_dataset
