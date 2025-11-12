# Enhanced SegFormer Nail Segmentation Training
# CHANGELOG:
# - Added COCO to PNG mask conversion utilities
# - Implemented proper warmup + cosine LR scheduler
# - Added early stopping with patience
# - Enhanced metrics computation and logging
# - Added smoke test configuration
# - Improved reproducibility with seed setting
# - Added proper checkpointing and model saving
# - Implemented boundary F1 metric
# - Added configuration management
# - Enhanced data validation and sanity checks
# - Docker and EC2 deployment readiness

import os
import sys
import json
import yaml
import random
import warnings
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from transformers import SegformerForSemanticSegmentation
from sklearn.metrics import confusion_matrix
import pickle

try:
    from pycocotools.coco import COCO
    from pycocotools import mask as coco_mask
    HAS_PYCOCOTOOLS = True
except ImportError:
    print("Warning: pycocotools not available. COCO conversion will not work.")
    HAS_PYCOCOTOOLS = False

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")

# =============================================================================
# CONFIGURATION MANAGEMENT
# =============================================================================

DEFAULT_CONFIG = {
    # Dataset paths
    'dataset_path': '/workspace/dataset',
    
    # Training parameters
    'batch_size': 4,
    'accumulation_steps': 2,
    'learning_rate': 1e-5,
    'weight_decay': 0.01,
    'max_iterations': 1500,
    'max_epochs': 100,
    
    # Model parameters
    'model_name': 'nvidia/segformer-b0-finetuned-ade-512-512',
    'num_classes': 2,
    'image_size': [512, 512],
    
    # Scheduler parameters
    'warmup_steps': 300,
    'scheduler_type': 'cosine_with_warmup',
    'min_lr': 2e-5,
    
    # Early stopping
    'patience': 15,
    'min_delta': 0.001,
    
    # System parameters
    'num_workers': 2,
    'pin_memory': True,
    'mixed_precision': True,
    
    # Reproducibility
    'seed': 42,
    
    # Paths
    'save_dir': '/workspace/checkpoints',
    'log_dir': '/workspace/logs',
    
    # Smoke test mode
    'smoke_test': False,
    'smoke_test_samples': 20,
    'smoke_test_iterations': 200,
    
    # Loss weights
    'dice_weight': 0.5,
    'focal_weight': 0.3,
    'ce_weight': 0.2,
    
    # Logging
    'log_level': 'INFO',
    'save_every_n_epochs': 2,
    'validate_every_n_epochs': 1,
}

def load_config(config_path: Optional[str] = None) -> Dict:
    """Load configuration from file or use defaults"""
    config = DEFAULT_CONFIG.copy()
    
    if config_path and os.path.exists(config_path):
        print(f"Loading config from {config_path}")
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            with open(config_path, 'r') as f:
                file_config = yaml.safe_load(f)
        else:
            with open(config_path, 'r') as f:
                file_config = json.load(f)
        
        config.update(file_config)
    else:
        print("Using default configuration")
    
    return config

def print_config(config: Dict):
    """Print current configuration"""
    print("=== TRAINING CONFIGURATION ===")
    for section in ['dataset_path', 'batch_size', 'accumulation_steps', 'learning_rate', 
                   'max_iterations', 'model_name', 'image_size', 'warmup_steps', 'patience']:
        if section in config:
            print(f"{section:20s}: {config[section]}")
    print(f"{'effective_batch':20s}: {config['batch_size'] * config['accumulation_steps']}")
    print("=" * 40)

# =============================================================================
# REPRODUCIBILITY SETUP
# =============================================================================

def set_seed(seed: int = 42):
    """Set seeds for reproducible training"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Seeds set to {seed} for reproducibility")
    
def clear_gpu_memory():
    """Clear GPU memory cache"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
# =============================================================================
# SYSTEM INFO AND DEVICE SETUP
# =============================================================================

def setup_device():
    """Setup device and print system info"""
    print("=== SYSTEM INFORMATION ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device

# =============================================================================
# COCO TO PNG MASK CONVERSION UTILITIES
# =============================================================================

def convert_coco_to_masks(dataset_root: str, splits: List[str] = ['train', 'val', 'test']):
    """
    Convert COCO annotations to binary PNG masks for each split
    
    Args:
        dataset_root: Path to dataset root containing split folders
        splits: List of split names to process
    """
    if not HAS_PYCOCOTOOLS:
        print("Error: pycocotools not available for COCO conversion")
        return
    
    dataset_root = Path(dataset_root)
    
    for split in splits:
        print(f"\n=== Processing {split.upper()} split ===")
        
        # Paths
        split_dir = dataset_root / split
        images_dir = split_dir / 'images'
        masks_dir = split_dir / 'masks'
        coco_json = split_dir / '_annotations.coco.json'
        
        # Create masks directory
        masks_dir.mkdir(exist_ok=True)
        
        # Check if COCO file exists
        if not coco_json.exists():
            print(f"COCO annotation file not found: {coco_json}")
            continue
            
        # Load COCO annotations
        try:
            coco = COCO(str(coco_json))
            print(f"Loaded COCO file: {len(coco.imgs)} images, {len(coco.anns)} annotations")
        except Exception as e:
            print(f"Error loading COCO file: {e}")
            continue
        
        # Get nail category IDs (any category with 'nail' in name or supercategory)
        nail_category_ids = []
        for cat_id, cat_info in coco.cats.items():
            if ('nail' in cat_info['name'].lower() or 
                'nail' in cat_info.get('supercategory', '').lower()):
                nail_category_ids.append(cat_id)
        
        print(f"Nail category IDs: {nail_category_ids}")
        
        # Process each image
        processed = 0
        skipped = 0
        
        for img_id, img_info in tqdm(coco.imgs.items(), desc=f"Converting {split}"):
            img_filename = img_info['file_name']
            img_path = images_dir / img_filename
            
            # Check if image exists
            if not img_path.exists():
                skipped += 1
                continue
            
            # Create binary mask
            height, width = img_info['height'], img_info['width']
            mask = np.zeros((height, width), dtype=np.uint8)
            
            # Get annotations for this image
            ann_ids = coco.getAnnIds(imgIds=[img_id])
            anns = coco.loadAnns(ann_ids)
            
            # Process each annotation
            for ann in anns:
                if ann['category_id'] in nail_category_ids:
                    # Handle different segmentation formats
                    if 'segmentation' in ann:
                        if isinstance(ann['segmentation'], list):
                            # Polygon format
                            for seg in ann['segmentation']:
                                if len(seg) >= 6:  # At least 3 points
                                    poly = np.array(seg).reshape(-1, 2)
                                    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
                        elif isinstance(ann['segmentation'], dict):
                            # RLE format
                            rle_mask = coco_mask.decode(ann['segmentation'])
                            mask = np.logical_or(mask, rle_mask).astype(np.uint8)
            
            # Save mask (binary: 0=background, 1=nail -> 0, 255 for PNG)
            mask_filename = img_path.stem + '.png'
            mask_path = masks_dir / mask_filename
            
            # Convert to 0/255 format and save
            mask_png = (mask * 255).astype(np.uint8)
            cv2.imwrite(str(mask_path), mask_png)
            
            processed += 1
        
        print(f"Processed: {processed}, Skipped: {skipped}")
        
        # Sanity check
        sanity_check_masks(split_dir, num_samples=5)

def sanity_check_masks(split_dir: Path, num_samples: int = 5):
    """
    Perform sanity checks on generated masks
    
    Args:
        split_dir: Path to split directory
        num_samples: Number of random samples to check
    """
    images_dir = split_dir / 'images'
    masks_dir = split_dir / 'masks'
    
    # Get all images
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    if len(image_files) == 0:
        print(f"No images found in {images_dir}")
        return
    
    # Sample random images
    sample_files = random.sample(image_files, min(num_samples, len(image_files)))
    
    print(f"\n--- Sanity Check for {split_dir.name} ---")
    all_good = True
    
    for img_path in sample_files:
        mask_path = masks_dir / (img_path.stem + '.png')
        
        if not mask_path.exists():
            print(f"MISSING: {mask_path.name}")
            all_good = False
            continue
        
        # Load image and mask
        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Check dimensions
        if img.shape[:2] != mask.shape[:2]:
            print(f"SIZE MISMATCH: {img_path.name} - img: {img.shape[:2]}, mask: {mask.shape}")
            all_good = False
            continue
        
        # Check mask values
        unique_vals = np.unique(mask)
        if not np.array_equal(np.sort(unique_vals), np.array([0, 255])) and len(unique_vals) > 1:
            if not (len(unique_vals) == 2 and 0 in unique_vals and 255 in unique_vals):
                print(f"VALUE ERROR: {mask_path.name} - unique values: {unique_vals}")
                all_good = False
                continue
        
        # Count nail pixels
        nail_pixels = np.sum(mask == 255)
        total_pixels = mask.size
        coverage = nail_pixels / total_pixels * 100
        
        print(f"OK: {img_path.name} - {mask.shape}, {coverage:.1f}% nail coverage")
    
    if all_good:
        print("All checks passed!")
    else:
        print("Some issues found - please review!")

# =============================================================================
# ENHANCED DATASET CLASS
# =============================================================================

class NailSegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: Tuple[int, int] = (512, 512),
        transform: Optional[A.Compose] = None,
        is_training: bool = True,
        max_samples: Optional[int] = None
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.transform = transform
        self.is_training = is_training
        
        # Get all image files
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(list(self.images_dir.glob(ext)))
        
        self.image_files = sorted(self.image_files)
        
        # Limit samples for smoke test
        if max_samples is not None:
            self.image_files = self.image_files[:max_samples]
        
        # Validate dataset
        self._validate_dataset()
        
        print(f"Dataset initialized: {len(self.image_files)} samples from {images_dir}")
    
    def _validate_dataset(self):
        """Validate that all images have corresponding masks"""
        valid_files = []
        missing_masks = []
        
        for img_path in self.image_files:
            mask_path = self.masks_dir / (img_path.stem + '.png')
            if mask_path.exists():
                valid_files.append(img_path)
            else:
                missing_masks.append(img_path.name)
        
        if missing_masks:
            print(f"Warning: {len(missing_masks)} images missing masks")
            if len(missing_masks) <= 10:
                print(f"Missing: {missing_masks}")
        
        self.image_files = valid_files
        print(f"Valid image-mask pairs: {len(self.image_files)}")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_files[idx]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask_path = self.masks_dir / (img_path.stem + '.png')
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Convert mask to binary (0, 1)
        mask = (mask > 127).astype(np.uint8)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            # Default resize and normalize
            image = cv2.resize(image, self.image_size)
            mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)
            
            # Convert to tensor
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()
        
        return {
            'pixel_values': image,
            'labels': mask,
            'image_path': str(img_path)
        }

# =============================================================================
# AUGMENTATION AND TRANSFORMS
# =============================================================================

def get_training_transforms(image_size: Tuple[int, int] = (512, 512), smoke_test: bool = False):
    """Training transforms with optional augmentation"""
    transforms = [
        A.Resize(image_size[0], image_size[1]),
    ]
    
    # Add augmentations only if not in smoke test mode
    if not smoke_test:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),  
            A.RandomRotate90(p=0.5),  # Increased 
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.3),  
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.15, p=0.3),  # Increased
            A.RandomGamma(gamma_limit=(90, 110), p=0.2),  # Increased from 0.2
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.1),  
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),  
        ])

    
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return A.Compose(transforms)

def get_validation_transforms(image_size: Tuple[int, int] = (512, 512)):
    """Validation transforms - no augmentation"""
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

# =============================================================================
# ENHANCED LOSS FUNCTIONS
# =============================================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.softmax(pred, dim=1)
        pred = pred[:, 1, :, :]  # Get nail class probability
        target = target.float()
        
        # Flatten tensors
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        # Dice coefficient
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1.0 - dice

class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CombinedLoss(nn.Module):
    def __init__(self, dice_weight: float = 0.5, focal_weight: float = 0.3, ce_weight: float = 0.2):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=1.0, gamma=2.0)
        self.ce_loss = nn.CrossEntropyLoss()
        
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.ce_weight = ce_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        ce = self.ce_loss(pred, target)
        
        total = (self.dice_weight * dice + 
                self.focal_weight * focal + 
                self.ce_weight * ce)
        
        return {
            'total_loss': total,
            'dice_loss': dice,
            'focal_loss': focal,
            'ce_loss': ce
        }

# =============================================================================
# ENHANCED METRICS
# =============================================================================

def calculate_iou(pred_mask: np.ndarray, true_mask: np.ndarray, num_classes: int = 2) -> Dict[str, float]:
    """Calculate IoU for each class and mean IoU"""
    ious = []
    
    for cls in range(num_classes):
        pred_cls = (pred_mask == cls)
        true_cls = (true_mask == cls)
        
        intersection = np.logical_and(pred_cls, true_cls).sum()
        union = np.logical_or(pred_cls, true_cls).sum()
        
        if union == 0:
            iou = 1.0 if intersection == 0 else 0.0
        else:
            iou = intersection / union
        ious.append(iou)
    
    return {
        'background_iou': ious[0],
        'nail_iou': ious[1],
        'mean_iou': np.mean(ious)
    }

def calculate_boundary_f1(pred_mask: np.ndarray, true_mask: np.ndarray, thickness: int = 2) -> float:
    """Calculate Boundary F1 score"""
    kernel = np.ones((thickness, thickness), np.uint8)
    
    # Get boundaries
    true_boundary = cv2.morphologyEx(true_mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    pred_boundary = cv2.morphologyEx(pred_mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
    
    # Calculate F1
    true_pos = np.logical_and(pred_boundary == 1, true_boundary == 1).sum()
    false_pos = np.logical_and(pred_boundary == 1, true_boundary == 0).sum()
    false_neg = np.logical_and(pred_boundary == 0, true_boundary == 1).sum()
    
    precision = true_pos / (true_pos + false_pos + 1e-8)
    recall = true_pos / (true_pos + false_neg + 1e-8)
    
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return f1

def calculate_dice_score(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Calculate Dice coefficient"""
    intersection = np.logical_and(pred_mask == 1, true_mask == 1).sum()
    dice = (2.0 * intersection) / (np.sum(pred_mask == 1) + np.sum(true_mask == 1) + 1e-8)
    return dice

def calculate_pixel_accuracy(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Calculate pixel accuracy"""
    correct = np.sum(pred_mask == true_mask)
    total = true_mask.size
    return correct / total

# =============================================================================
# ENHANCED MODEL CREATION
# =============================================================================

def create_segformer_model(num_classes: int = 2, model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512"):
    """Create SegFormer model with proper initialization"""
    print(f"Loading SegFormer model: {model_name}")
    
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    
    # Properly initialize the decode head classifier
    model.decode_head.classifier = nn.Conv2d(
        model.decode_head.classifier.in_channels,
        num_classes,
        kernel_size=1,
        bias=True
    )
    
    # Initialize the new classifier layer
    nn.init.xavier_uniform_(model.decode_head.classifier.weight)
    if model.decode_head.classifier.bias is not None:
        nn.init.zeros_(model.decode_head.classifier.bias)
    
    return model

# =============================================================================
# WARMUP SCHEDULER
# =============================================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_step = 0
    
    def step(self):
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            lr = self.base_lr * (self.current_step / self.warmup_steps)
        else:
            # Cosine annealing
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
    
    def get_last_lr(self):
        return [param_group['lr'] for param_group in self.optimizer.param_groups]

# =============================================================================
# ENHANCED TRAINER CLASS
# =============================================================================

class SegFormerTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        config: Dict
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Scheduler
        total_steps = min(config['max_iterations'], len(train_loader) * config['max_epochs'])
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=config['warmup_steps'],
            total_steps=total_steps,
            min_lr=config['min_lr']
        )
        
        # Loss function
        self.criterion = CombinedLoss(
            dice_weight=config['dice_weight'],
            focal_weight=config['focal_weight'],
            ce_weight=config['ce_weight']
        )
        
        # Mixed precision
        self.scaler = GradScaler() if config['mixed_precision'] else None
        
        # Tracking
        self.metrics = {
            'train_losses': [],
            'val_losses': [],
            'val_ious': [],
            'val_boundary_f1s': [],
            'val_dice_scores': [],
            'val_pixel_accuracies': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_val_iou = 0.0
        self.best_model_state = None
        self.patience_counter = 0
        self.global_step = 0
        
        # Create directories
        os.makedirs(config['save_dir'], exist_ok=True)
        os.makedirs(config['log_dir'], exist_ok=True)
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        dice_loss = 0.0
        focal_loss = 0.0
        ce_loss = 0.0
        
        train_iter = iter(self.train_loader)
        pbar = tqdm(range(len(self.train_loader)), desc="Training")
        
        for step in pbar:
            try:
                batch = next(train_iter)
            except StopIteration:
                break
            
            pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = self.model(pixel_values=pixel_values)
                    logits = outputs.logits
                    
                    # Resize logits to match label size
                    logits = F.interpolate(logits, size=labels.shape[-2:], 
                                         mode='bilinear', align_corners=False)
                    
                    loss_dict = self.criterion(logits, labels)
                    loss = loss_dict['total_loss'] / self.config['accumulation_steps']
                
                # Backward pass
                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                
                logits = F.interpolate(logits, size=labels.shape[-2:], 
                                     mode='bilinear', align_corners=False)
                
                loss_dict = self.criterion(logits, labels)
                loss = loss_dict['total_loss'] / self.config['accumulation_steps']
                
                loss.backward()
            
            # Optimizer step
            if (step + 1) % self.config['accumulation_steps'] == 0:
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.scheduler.step()
                self.global_step += 1
            
            # Update metrics
            total_loss += loss_dict['total_loss'].item()
            dice_loss += loss_dict['dice_loss'].item()
            focal_loss += loss_dict['focal_loss'].item()
            ce_loss += loss_dict['ce_loss'].item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{total_loss / (step + 1):.4f}",
                'LR': f"{self.scheduler.get_last_lr()[0]:.2e}",
                'Step': self.global_step
            })
            if step % 50 == 0:  # Clear memory every 50 steps
                clear_gpu_memory()
            # Check if we've reached max iterations
            if self.global_step >= self.config['max_iterations']:
                break
        
        # Store learning rate
        self.metrics['learning_rates'].append(self.scheduler.get_last_lr()[0])
        
        return {
            'total_loss': total_loss / len(self.train_loader),
            'dice_loss': dice_loss / len(self.train_loader),
            'focal_loss': focal_loss / len(self.train_loader),
            'ce_loss': ce_loss / len(self.train_loader)
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        all_ious = []
        all_boundary_f1s = []
        all_dice_scores = []
        all_pixel_accuracies = []
        
        pbar = tqdm(self.val_loader, desc="Validation")
        
        for batch in pbar:
            pixel_values = batch['pixel_values'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)
            
            # Forward pass
            if self.scaler:
                with autocast():
                    outputs = self.model(pixel_values=pixel_values)
                    logits = outputs.logits
                    
                    # Resize logits to match label size
                    logits = F.interpolate(logits, size=labels.shape[-2:], 
                                         mode='bilinear', align_corners=False)
                    
                    loss_dict = self.criterion(logits, labels)
                    loss = loss_dict['total_loss']
            else:
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                
                logits = F.interpolate(logits, size=labels.shape[-2:], 
                                     mode='bilinear', align_corners=False)
                
                loss_dict = self.criterion(logits, labels)
                loss = loss_dict['total_loss']
            
            total_loss += loss.item()
            
            # Get predictions
            predictions = torch.argmax(logits, dim=1)
            
            # Calculate metrics for each sample in batch
            for i in range(predictions.shape[0]):
                pred_np = predictions[i].cpu().numpy().astype(np.uint8)
                true_np = labels[i].cpu().numpy().astype(np.uint8)
                
                # IoU
                iou_metrics = calculate_iou(pred_np, true_np)
                all_ious.append(iou_metrics['mean_iou'])
                
                # Boundary F1
                boundary_f1 = calculate_boundary_f1(pred_np, true_np)
                all_boundary_f1s.append(boundary_f1)
                
                # Dice score
                dice = calculate_dice_score(pred_np, true_np)
                all_dice_scores.append(dice)
                
                # Pixel accuracy
                pixel_acc = calculate_pixel_accuracy(pred_np, true_np)
                all_pixel_accuracies.append(pixel_acc)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f"{total_loss / (pbar.n + 1):.4f}",
                'IoU': f"{np.mean(all_ious):.3f}",
                'Dice': f"{np.mean(all_dice_scores):.3f}"
            })
        
        return {
            'val_loss': total_loss / len(self.val_loader),
            'val_iou': np.mean(all_ious),
            'val_boundary_f1': np.mean(all_boundary_f1s),
            'val_dice': np.mean(all_dice_scores),
            'val_pixel_accuracy': np.mean(all_pixel_accuracies)
        }
    
    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.config['max_epochs']} epochs or {self.config['max_iterations']} iterations")
        
        for epoch in range(self.config['max_epochs']):
            print(f"\n=== Epoch {epoch + 1}/{self.config['max_epochs']} ===")
            
            # Train epoch
            train_metrics = self.train_epoch()
            self.metrics['train_losses'].append(train_metrics['total_loss'])
            
            # Validate
            val_metrics = self.validate()
            self.metrics['val_losses'].append(val_metrics['val_loss'])
            self.metrics['val_ious'].append(val_metrics['val_iou'])
            self.metrics['val_boundary_f1s'].append(val_metrics['val_boundary_f1'])
            self.metrics['val_dice_scores'].append(val_metrics['val_dice'])
            self.metrics['val_pixel_accuracies'].append(val_metrics['val_pixel_accuracy'])
            
            # Print metrics
            print(f"Train Loss: {train_metrics['total_loss']:.4f}")
            print(f"Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"Val IoU: {val_metrics['val_iou']:.4f}")
            print(f"Val Dice: {val_metrics['val_dice']:.4f}")
            print(f"Val BF1: {val_metrics['val_boundary_f1']:.4f}")
            print(f"Val PixAcc: {val_metrics['val_pixel_accuracy']:.4f}")
            
            # Early stopping and best model saving
            current_val_iou = val_metrics['val_iou']
            
            if current_val_iou > self.best_val_iou + self.config['min_delta']:
                self.best_val_iou = current_val_iou
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
                
                # Save best model
                self.save_checkpoint(epoch, is_best=True)
                print(f"New best model! Val IoU: {self.best_val_iou:.4f}")
            else:
                self.patience_counter += 1
                print(f"No improvement. Patience: {self.patience_counter}/{self.config['patience']}")
            
            # Save regular checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, is_best=False)
            
            # Early stopping
            if self.patience_counter >= self.config['patience']:
                print(f"Early stopping triggered after {epoch + 1} epochs")
                break
            
            # Check if we've reached max iterations
            if self.global_step >= self.config['max_iterations']:
                print(f"Max iterations ({self.config['max_iterations']}) reached")
                break
        
        # Save final model
        self.save_checkpoint(epoch, is_best=False, final=True)
        
        # Load best model for final evaluation
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("Loaded best model for final evaluation")
    
    def save_checkpoint(self, epoch: int, is_best: bool = False, final: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_step': self.scheduler.current_step,
            'best_val_iou': self.best_val_iou,
            'global_step': self.global_step,
            'config': self.config,
            'metrics': self.metrics
        }
        
        if is_best:
            path = os.path.join(self.config['save_dir'], 'best_model.pth')
            torch.save(checkpoint, path)
            print(f"Saved best model to {path}")
        
        if final:
            path = os.path.join(self.config['save_dir'], 'final_model.pth')
            torch.save(checkpoint, path)
            print(f"Saved final model to {path}")
        
        # Regular checkpoint
        path = os.path.join(self.config['save_dir'], f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.current_step = checkpoint['scheduler_step']
        self.best_val_iou = checkpoint['best_val_iou']
        self.global_step = checkpoint['global_step']
        self.metrics = checkpoint['metrics']
        
        print(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint['epoch']

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def plot_training_curves(metrics: Dict, save_path: str = None):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    axes[0, 0].plot(metrics['train_losses'], label='Train Loss', alpha=0.8)
    axes[0, 0].plot(metrics['val_losses'], label='Val Loss', alpha=0.8)
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # IoU curve
    axes[0, 1].plot(metrics['val_ious'], label='Val IoU', color='green', alpha=0.8)
    axes[0, 1].set_title('Validation IoU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Dice score
    axes[1, 0].plot(metrics['val_dice_scores'], label='Val Dice', color='blue', alpha=0.8)
    axes[1, 0].set_title('Validation Dice Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Dice Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 1].plot(metrics['learning_rates'], label='Learning Rate', color='red', alpha=0.8)
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()

def visualize_predictions(model, val_loader, device, num_samples: int = 4, save_path: str = None):
    """Visualize model predictions"""
    model.eval()
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= num_samples:
                break
            
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            # Get prediction
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
            
            logits = F.interpolate(logits, size=labels.shape[-2:], 
                                 mode='bilinear', align_corners=False)
            predictions = torch.argmax(logits, dim=1)
            
            # Convert to numpy
            image = pixel_values[0].cpu().numpy()
            true_mask = labels[0].cpu().numpy()
            pred_mask = predictions[0].cpu().numpy()
            
            # Denormalize image
            mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
            image = image * std + mean
            image = np.clip(image.transpose(1, 2, 0), 0, 1)
            
            # Plot
            axes[i, 0].imshow(image)
            axes[i, 0].set_title('Original Image')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(true_mask, cmap='gray')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions visualization saved to {save_path}")
    
    plt.show()

def inference_single_image(model, image_path: str, device, image_size: Tuple[int, int] = (512, 512)):
    """Run inference on a single image"""
    model.eval()
    
    # Load and preprocess image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_size = image.shape[:2]
    
    # Transform
    transform = get_validation_transforms(image_size)
    transformed = transform(image=image)
    pixel_values = transformed['image'].unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values)
        logits = outputs.logits
        
        # Resize back to original size
        logits = F.interpolate(logits, size=original_size, 
                             mode='bilinear', align_corners=False)
        
        prediction = torch.argmax(logits, dim=1)
        prediction = prediction[0].cpu().numpy().astype(np.uint8)
    
    return prediction, image

def export_to_onnx(model, device, output_path: str, image_size: Tuple[int, int] = (512, 512)):
    """Export model to ONNX format"""
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, image_size[0], image_size[1]).to(device)
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['pixel_values'],
        output_names=['logits'],
        dynamic_axes={
            'pixel_values': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to ONNX: {output_path}")

# =============================================================================
# MAIN PIPELINE FUNCTIONS
# =============================================================================

def setup_smoke_test(config: Dict) -> Dict:
    """Setup configuration for smoke test"""
    smoke_config = config.copy()
    smoke_config.update({
        'smoke_test': True,
        'max_iterations': smoke_config['smoke_test_iterations'],
        'max_epochs': 5,
        'batch_size': 2,
        'accumulation_steps': 1,
        'warmup_steps': 50,
        'patience': 3,
        'num_workers': 0,
    })
    
    print("=== SMOKE TEST MODE ENABLED ===")
    print(f"Max iterations: {smoke_config['max_iterations']}")
    print(f"Max samples per split: {smoke_config['smoke_test_samples']}")
    print("=" * 40)
    
    return smoke_config

def create_data_loaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation data loaders"""
    dataset_path = Path(config['dataset_path'])
    image_size = tuple(config['image_size'])
    
    # Paths
    train_images = dataset_path / 'train' / 'images'
    train_masks = dataset_path / 'train' / 'masks'
    val_images = dataset_path / 'val' / 'images'
    val_masks = dataset_path / 'val' / 'masks'
    
    # Check if directories exist
    for path in [train_images, train_masks, val_images, val_masks]:
        if not path.exists():
            raise FileNotFoundError(f"Required directory not found: {path}")
    
    # Transforms
    train_transform = get_training_transforms(image_size, config.get('smoke_test', False))
    val_transform = get_validation_transforms(image_size)
    
    # Datasets
    max_samples = config['smoke_test_samples'] if config.get('smoke_test', False) else None
    
    train_dataset = NailSegmentationDataset(
        train_images, train_masks, image_size, train_transform, 
        is_training=True, max_samples=max_samples
    )
    
    val_dataset = NailSegmentationDataset(
        val_images, val_masks, image_size, val_transform, 
        is_training=False, max_samples=max_samples
    )
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory'],
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=config['pin_memory']
    )
    
    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Val dataset: {len(val_dataset)} samples")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    return train_loader, val_loader

def main_training_pipeline(config: Dict):
    """Main training pipeline"""
    print_config(config)
    
    # Setup
    set_seed(config['seed'])
    device = setup_device()
    
    # Create data loaders
    train_loader, val_loader = create_data_loaders(config)
    
    # Create model
    model = create_segformer_model(config['num_classes'], config['model_name'])
    
    # Create trainer
    trainer = SegFormerTrainer(model, train_loader, val_loader, device, config)
    
    # Train
    trainer.train()
    
    # Plot training curves
    plot_path = os.path.join(config['log_dir'], 'training_curves.png')
    plot_training_curves(trainer.metrics, plot_path)
    
    # Visualize predictions
    viz_path = os.path.join(config['log_dir'], 'predictions.png')
    visualize_predictions(trainer.model, val_loader, device, num_samples=4, save_path=viz_path)
    
    # Export to ONNX
    onnx_path = os.path.join(config['save_dir'], 'model.onnx')
    export_to_onnx(trainer.model, device, onnx_path, tuple(config['image_size']))
    
    # Save metrics
    metrics_path = os.path.join(config['log_dir'], 'metrics.pkl')
    with open(metrics_path, 'wb') as f:
        pickle.dump(trainer.metrics, f)
    
    print(f"\nTraining completed!")
    print(f"Best validation IoU: {trainer.best_val_iou:.4f}")
    print(f"Models saved to: {config['save_dir']}")
    print(f"Logs saved to: {config['log_dir']}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SegFormer Nail Segmentation Training")
    parser.add_argument("--config", type=str, help="Path to config file (YAML or JSON)")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test")
    parser.add_argument("--convert-coco", action="store_true", help="Convert COCO annotations to masks")
    parser.add_argument("--dataset-path", type=str, help="Path to dataset root")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override dataset path if provided
    if args.dataset_path:
        config['dataset_path'] = args.dataset_path
    
    # Convert COCO annotations if requested
    if args.convert_coco:
        print("Converting COCO annotations to PNG masks...")
        convert_coco_to_masks(config['dataset_path'])
        print("COCO conversion completed!")
        sys.exit(0)
    
    # Setup smoke test if requested
    if args.smoke_test:
        config = setup_smoke_test(config)
    
    # Run training
    try:
        main_training_pipeline(config)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nError during training: {e}")
        raise