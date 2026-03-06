"""
Utility functions for Vehicle Re-identification project
"""
import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import cv2


def set_seed(seed=42):
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """
    Count total and trainable parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        total_params, trainable_params
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def print_model_summary(model):
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
    """
    print("\n" + "="*60)
    print("Model Summary")
    print("="*60)
    
    total_params, trainable_params = count_parameters(model)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("="*60 + "\n")


def visualize_batch(images, labels=None, predictions=None, num_images=8):
    """
    Visualize a batch of images
    
    Args:
        images: Batch of images [B, C, H, W]
        labels: Ground truth labels (optional)
        predictions: Predicted labels (optional)
        num_images: Number of images to display
    """
    # Denormalize images
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    images = images[:num_images].cpu().numpy()
    images = images.transpose(0, 2, 3, 1)  # [B, H, W, C]
    images = images * std + mean
    images = np.clip(images, 0, 1)
    
    # Create grid
    rows = 2
    cols = num_images // rows
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(min(num_images, len(images))):
        axes[i].imshow(images[i])
        
        # Add title
        title = ""
        if labels is not None:
            title += f"GT: {labels[i]}"
        if predictions is not None:
            title += f" | Pred: {predictions[i]}"
        
        axes[i].set_title(title, fontsize=9)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def visualize_triplets(anchor, positive, negative, save_path=None):
    """
    Visualize triplet examples
    
    Args:
        anchor: Anchor images [B, C, H, W]
        positive: Positive images [B, C, H, W]
        negative: Negative images [B, C, H, W]
        save_path: Path to save visualization
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    def denormalize(img):
        img = img.cpu().numpy().transpose(1, 2, 0)
        img = img * std + mean
        return np.clip(img, 0, 1)
    
    num_samples = min(4, anchor.shape[0])
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(8, num_samples*2.5))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Anchor
        axes[i, 0].imshow(denormalize(anchor[i]))
        axes[i, 0].set_title("Anchor", fontsize=10, weight='bold')
        axes[i, 0].axis('off')
        
        # Positive
        axes[i, 1].imshow(denormalize(positive[i]))
        axes[i, 1].set_title("Positive (Same Vehicle)", fontsize=10, color='green')
        axes[i, 1].axis('off')
        
        # Negative
        axes[i, 2].imshow(denormalize(negative[i]))
        axes[i, 2].set_title("Negative (Different Vehicle)", fontsize=10, color='red')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_training_curves(history, save_path=None):
    """
    Plot training curves (loss, accuracy, etc.)
    
    Args:
        history: Dictionary with training history
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss
    if 'train_loss' in history:
        axes[0].plot(history['train_loss'], label='Train Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
    
    # Rank-1
    if 'rank1' in history:
        axes[1].plot(history['rank1'], marker='o', label='Rank-1')
        axes[1].set_xlabel('Evaluation Step')
        axes[1].set_ylabel('Rank-1 Accuracy')
        axes[1].set_title('Rank-1 Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    # mAP
    if 'mAP' in history:
        axes[2].plot(history['mAP'], marker='s', label='mAP', color='orange')
        axes[2].set_xlabel('Evaluation Step')
        axes[2].set_ylabel('mAP')
        axes[2].set_title('Mean Average Precision')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def create_submission_folder(save_dir):
    """
    Create organized folder structure for submission
    
    Args:
        save_dir: Base directory
    """
    folders = [
        'checkpoints',
        'logs',
        'results',
        'visualizations'
    ]
    
    for folder in folders:
        path = os.path.join(save_dir, folder)
        os.makedirs(path, exist_ok=True)
        print(f"Created: {path}")


def download_veri_dataset(save_dir='./data'):
    """
    Instructions for downloading VeRi dataset
    
    Args:
        save_dir: Directory to save dataset
    """
    print("\n" + "="*60)
    print("VeRi Dataset Download Instructions")
    print("="*60)
    print("\nOption 1: Kaggle")
    print("  1. Install kagglehub: pip install kagglehub")
    print("  2. Run the following code:")
    print('     import kagglehub')
    print('     path = kagglehub.dataset_download(')
    print('         "abhyudaya12/veri-vehicle-re-identification-dataset"')
    print('     )')
    print("\nOption 2: GitHub")
    print("  1. Clone the repository:")
    print("     git clone https://github.com/VehicleReId/VeRidataset.git")
    print("\nOption 3: Manual Download")
    print("  Visit: https://github.com/VehicleReId/VeRidataset")
    print("\nExpected structure:")
    print(f"  {save_dir}/")
    print("  └── VeRi/")
    print("      ├── image_train/")
    print("      ├── image_query/")
    print("      └── image_test/")
    print("="*60 + "\n")


def verify_dataset(dataset_root):
    """
    Verify that dataset is properly downloaded and structured
    
    Args:
        dataset_root: Root directory of VeRi dataset
        
    Returns:
        is_valid: Boolean indicating if dataset is valid
    """
    required_dirs = ['image_train', 'image_query', 'image_test']
    
    print("\nVerifying dataset...")
    is_valid = True
    
    if not os.path.exists(dataset_root):
        print(f"❌ Dataset root not found: {dataset_root}")
        return False
    
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_root, dir_name)
        if not os.path.exists(dir_path):
            print(f"❌ Missing directory: {dir_name}")
            is_valid = False
        else:
            num_images = len([f for f in os.listdir(dir_path) if f.endswith(('.jpg', '.png'))])
            print(f"✓ {dir_name}: {num_images} images")
    
    if is_valid:
        print("\n✓ Dataset verification successful!")
    else:
        print("\n❌ Dataset verification failed. Please check the structure.")
    
    return is_valid


def create_gif_from_images(image_paths, output_path, duration=500):
    """
    Create GIF from list of image paths
    
    Args:
        image_paths: List of paths to images
        output_path: Path to save GIF
        duration: Duration per frame in milliseconds
    """
    images = [Image.open(img_path) for img_path in image_paths]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0
    )
    print(f"GIF saved to: {output_path}")


class AverageMeter:
    """
    Computes and stores the average and current value
    """
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    set_seed(42)
    print("✓ Random seed set")
    
    # Test dataset verification
    verify_dataset('./data/VeRi')
    
    # Print download instructions
    download_veri_dataset()
