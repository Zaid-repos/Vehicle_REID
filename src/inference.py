"""
Inference script for Vehicle Re-identification
Use a trained model to find matching vehicles
"""
import torch
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt

from config import Config
from model import build_model
from dataset import get_transforms


class VehicleReIDInference:
    """
    Inference engine for vehicle re-identification
    """
    
    def __init__(self, checkpoint_path, config=None):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            config: Config object (optional, will be loaded from checkpoint)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load config
        if config is None:
            if 'config' in checkpoint:
                self.config = checkpoint['config']
            else:
                self.config = Config()
        else:
            self.config = config
        
        # Build model
        self.model = build_model(self.config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded from {checkpoint_path}")
        print(f"Device: {self.device}")
        
        # Get transform
        self.transform = get_transforms('test', self.config.IMAGE_SIZE)
        
        # Cache for gallery features
        self.gallery_features = None
        self.gallery_paths = None
        self.gallery_ids = None
    
    def extract_feature(self, image_path):
        """
        Extract feature embedding from single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            feature: Feature embedding vector
        """
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Extract feature
        with torch.no_grad():
            feature = self.model(img_tensor)
        
        return feature.cpu().numpy()[0]
    
    def build_gallery(self, gallery_dir):
        """
        Build feature gallery from directory of images
        
        Args:
            gallery_dir: Directory containing gallery images
        """
        print(f"Building gallery from {gallery_dir}...")
        
        image_files = [f for f in os.listdir(gallery_dir) 
                      if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        features = []
        paths = []
        ids = []
        
        for img_file in image_files:
            img_path = os.path.join(gallery_dir, img_file)
            feature = self.extract_feature(img_path)
            
            features.append(feature)
            paths.append(img_path)
            
            # Extract vehicle ID from filename (format: vehicleID_cameraID_...)
            vehicle_id = img_file.split('_')[0]
            ids.append(vehicle_id)
        
        self.gallery_features = np.array(features)
        self.gallery_paths = paths
        self.gallery_ids = ids
        
        print(f"Gallery built: {len(paths)} images")
    
    def search(self, query_image_path, top_k=10):
        """
        Search for similar vehicles in gallery
        
        Args:
            query_image_path: Path to query image
            top_k: Number of top results to return
            
        Returns:
            results: List of (image_path, vehicle_id, distance) tuples
        """
        if self.gallery_features is None:
            raise ValueError("Gallery not built. Call build_gallery() first.")
        
        # Extract query feature
        query_feature = self.extract_feature(query_image_path)
        
        # Compute distances
        distances = np.linalg.norm(
            self.gallery_features - query_feature, 
            axis=1
        )
        
        # Get top-k indices
        top_indices = np.argsort(distances)[:top_k]
        
        # Prepare results
        results = []
        for idx in top_indices:
            results.append({
                'path': self.gallery_paths[idx],
                'vehicle_id': self.gallery_ids[idx],
                'distance': distances[idx]
            })
        
        return results
    
    def visualize_results(self, query_image_path, results, save_path=None):
        """
        Visualize search results
        
        Args:
            query_image_path: Path to query image
            results: Search results from search()
            save_path: Path to save visualization (optional)
        """
        query_img = Image.open(query_image_path)
        query_id = query_image_path.split(os.sep)[-1].split('_')[0]
        
        top_k = len(results)
        
        # Create figure
        fig, axes = plt.subplots(2, (top_k // 2) + 1, figsize=(18, 6))
        
        # Show query
        axes[0, 0].imshow(query_img)
        axes[0, 0].set_title(f"QUERY\nVehicle: {query_id}", 
                            fontsize=12, weight='bold', color='blue')
        axes[0, 0].axis('off')
        axes[1, 0].axis('off')
        
        # Show results
        for i, result in enumerate(results):
            row = i // (top_k // 2)
            col = (i % (top_k // 2)) + 1
            
            img = Image.open(result['path'])
            axes[row, col].imshow(img)
            
            # Check if correct match
            is_match = (result['vehicle_id'] == query_id)
            color = 'green' if is_match else 'red'
            symbol = '✓' if is_match else '✗'
            
            axes[row, col].set_title(
                f"Rank {i+1} {symbol}\nID: {result['vehicle_id']}\nDist: {result['distance']:.3f}",
                fontsize=10,
                color=color,
                weight='bold' if is_match else 'normal'
            )
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.show()
    
    def batch_search(self, query_dir, top_k=10):
        """
        Search for multiple queries
        
        Args:
            query_dir: Directory containing query images
            top_k: Number of results per query
            
        Returns:
            all_results: Dictionary mapping query paths to results
        """
        query_files = [f for f in os.listdir(query_dir)
                      if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        all_results = {}
        
        print(f"Processing {len(query_files)} queries...")
        
        for query_file in query_files:
            query_path = os.path.join(query_dir, query_file)
            results = self.search(query_path, top_k=top_k)
            all_results[query_path] = results
        
        return all_results


def main():
    """Example usage"""
    # Configuration
    config = Config()
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
    
    # Create inference engine
    inference = VehicleReIDInference(checkpoint_path, config)
    
    # Build gallery
    gallery_dir = os.path.join(config.DATASET_ROOT, 'image_test')
    inference.build_gallery(gallery_dir)
    
    # Search for a query
    query_dir = os.path.join(config.DATASET_ROOT, 'image_query')
    query_files = os.listdir(query_dir)
    
    if len(query_files) > 0:
        query_path = os.path.join(query_dir, query_files[0])
        print(f"\nSearching for: {query_path}")
        
        results = inference.search(query_path, top_k=10)
        
        print(f"\nTop 10 Results:")
        for i, result in enumerate(results):
            print(f"{i+1}. Vehicle {result['vehicle_id']} - Distance: {result['distance']:.4f}")
        
        # Visualize
        inference.visualize_results(query_path, results)
    else:
        print("No query images found")


if __name__ == "__main__":
    main()
