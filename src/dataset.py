"""
Dataset loader for VeRi Vehicle Re-identification Dataset
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random
from collections import defaultdict


class VeRiDataset(Dataset):
    """
    VeRi Dataset for vehicle re-identification
    
    Dataset structure:
    - image_train/: Training images (format: vehicleID_cameraID_timestamp_index.jpg)
    - image_query/: Query images 
    - image_test/: Gallery images for testing
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of VeRi dataset
            split: 'train', 'query', or 'gallery'
            transform: Transformations to apply to images
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # Map split to directory names
        split_dirs = {
            'train': 'image_train',
            'query': 'image_query', 
            'gallery': 'image_test'
        }
        
        self.img_dir = os.path.join(root_dir, split_dirs[split])
        
        # Load image paths and labels
        self.img_paths = []
        self.vehicle_ids = []
        self.camera_ids = []
        
        self._load_data()
        
        # Create label mapping
        unique_ids = sorted(list(set(self.vehicle_ids)))
        self.id_to_label = {vid: idx for idx, vid in enumerate(unique_ids)}
        self.labels = [self.id_to_label[vid] for vid in self.vehicle_ids]
        
        self.num_classes = len(unique_ids)
        
    def _load_data(self):
        """Load image paths and extract vehicle IDs from filenames"""
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Directory not found: {self.img_dir}")
            
        for img_name in sorted(os.listdir(self.img_dir)):
            if img_name.endswith(('.jpg', '.png')):
                img_path = os.path.join(self.img_dir, img_name)
                
                # Parse filename: vehicleID_cameraID_timestamp_index.jpg
                parts = img_name.split('_')
                if len(parts) >= 2:
                    vehicle_id = parts[0]
                    camera_id = parts[1] if len(parts) > 1 else 'c000'
                    
                    self.img_paths.append(img_path)
                    self.vehicle_ids.append(vehicle_id)
                    self.camera_ids.append(camera_id)
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        label = self.labels[idx]
        vehicle_id = self.vehicle_ids[idx]
        camera_id = self.camera_ids[idx]
        
        # Load image
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        return {
            'image': img,
            'label': label,
            'vehicle_id': vehicle_id,
            'camera_id': camera_id,
            'path': img_path
        }
    
    def get_num_classes(self):
        return self.num_classes


class TripletDataset(Dataset):
    """
    Dataset that returns triplets (anchor, positive, negative) for triplet loss
    """
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # Group images by vehicle ID
        self.vehicle_dict = defaultdict(list)
        self.img_dir = os.path.join(root_dir, 'image_train')
        
        for img_name in sorted(os.listdir(self.img_dir)):
            if img_name.endswith(('.jpg', '.png')):
                vehicle_id = img_name.split('_')[0]
                img_path = os.path.join(self.img_dir, img_name)
                self.vehicle_dict[vehicle_id].append(img_path)
        
        # Filter out vehicles with only one image
        self.vehicle_dict = {k: v for k, v in self.vehicle_dict.items() if len(v) > 1}
        self.vehicle_ids = list(self.vehicle_dict.keys())
        
        # Create flat list for indexing
        self.samples = []
        for vid in self.vehicle_ids:
            for img_path in self.vehicle_dict[vid]:
                self.samples.append((img_path, vid))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        anchor_path, anchor_id = self.samples[idx]
        
        # Get positive (same vehicle, different image)
        positive_candidates = [p for p in self.vehicle_dict[anchor_id] if p != anchor_path]
        if len(positive_candidates) == 0:
            positive_path = anchor_path  # Fallback
        else:
            positive_path = random.choice(positive_candidates)
        
        # Get negative (different vehicle)
        negative_id = random.choice([vid for vid in self.vehicle_ids if vid != anchor_id])
        negative_path = random.choice(self.vehicle_dict[negative_id])
        
        # Load images
        anchor_img = Image.open(anchor_path).convert('RGB')
        positive_img = Image.open(positive_path).convert('RGB')
        negative_img = Image.open(negative_path).convert('RGB')
        
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)
        
        return {
            'anchor': anchor_img,
            'positive': positive_img,
            'negative': negative_img,
            'anchor_id': anchor_id
        }


def get_transforms(split='train', img_size=(256, 256)):
    """
    Get data transforms for different splits
    
    Args:
        split: 'train' or 'test'
        img_size: Target image size (height, width)
    """
    if split == 'train':
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.4))
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_dataloaders(config):
    """
    Create train, query, and gallery dataloaders
    
    Args:
        config: Configuration object
        
    Returns:
        train_loader, query_loader, gallery_loader
    """
    # Transforms
    train_transform = get_transforms('train', config.IMAGE_SIZE)
    test_transform = get_transforms('test', config.IMAGE_SIZE)
    
    # Datasets
    train_dataset = TripletDataset(config.DATASET_ROOT, transform=train_transform)
    query_dataset = VeRiDataset(config.DATASET_ROOT, split='query', transform=test_transform)
    gallery_dataset = VeRiDataset(config.DATASET_ROOT, split='gallery', transform=test_transform)
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    query_loader = DataLoader(
        query_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    return train_loader, query_loader, gallery_loader
