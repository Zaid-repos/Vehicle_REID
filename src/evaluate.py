"""
Evaluation script for Vehicle Re-identification
Implements Rank-K accuracy and mean Average Precision (mAP)
"""
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
import os


def extract_features(model, data_loader, device):
    """
    Extract feature embeddings for all images in dataloader
    
    Args:
        model: Feature extraction model
        data_loader: DataLoader with images
        device: Device to run on
        
    Returns:
        features: Numpy array of features [N, embedding_dim]
        labels: Numpy array of labels [N]
        camera_ids: List of camera IDs
        paths: List of image paths
    """
    model.eval()
    
    features_list = []
    labels_list = []
    camera_ids_list = []
    paths_list = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Extracting features"):
            images = batch['image'].to(device)
            labels = batch['label']
            
            # Extract features
            embeddings = model(images)
            
            features_list.append(embeddings.cpu())
            labels_list.append(labels)
            camera_ids_list.extend(batch['camera_id'])
            paths_list.extend(batch['path'])
    
    # Concatenate all features
    features = torch.cat(features_list, dim=0).numpy()
    labels = torch.cat(labels_list, dim=0).numpy()
    
    return features, labels, camera_ids_list, paths_list


def compute_distance_matrix(query_features, gallery_features, metric='euclidean'):
    """
    Compute distance matrix between query and gallery features
    
    Args:
        query_features: Query features [num_query, embedding_dim]
        gallery_features: Gallery features [num_gallery, embedding_dim]
        metric: Distance metric ('euclidean' or 'cosine')
        
    Returns:
        dist_matrix: Distance matrix [num_query, num_gallery]
    """
    if metric == 'euclidean':
        # Euclidean distance
        # dist(q, g) = sqrt(sum((q - g)^2))
        dist_matrix = np.sqrt(
            np.sum(query_features**2, axis=1, keepdims=True) +
            np.sum(gallery_features**2, axis=1, keepdims=True).T -
            2 * np.dot(query_features, gallery_features.T)
        )
    elif metric == 'cosine':
        # Cosine distance = 1 - cosine similarity
        # Features are already L2-normalized, so just dot product
        similarity = np.dot(query_features, gallery_features.T)
        dist_matrix = 1 - similarity
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return dist_matrix


def evaluate_ranking(dist_matrix, query_labels, gallery_labels, 
                     query_cam_ids, gallery_cam_ids, top_k=[1, 5, 10]):
    """
    Evaluate ranking metrics (Rank-K accuracy and mAP)
    
    Args:
        dist_matrix: Distance matrix [num_query, num_gallery]
        query_labels: Query labels [num_query]
        gallery_labels: Gallery labels [num_gallery]
        query_cam_ids: Query camera IDs
        gallery_cam_ids: Gallery camera IDs
        top_k: List of K values for Rank-K accuracy
        
    Returns:
        cmc: Cumulative matching characteristics (CMC curve)
        mAP: Mean average precision
    """
    num_query = dist_matrix.shape[0]
    num_gallery = dist_matrix.shape[1]
    
    # Sort gallery by distance for each query
    indices = np.argsort(dist_matrix, axis=1)  # [num_query, num_gallery]
    
    # Compute CMC and AP
    cmc = np.zeros(num_gallery)
    ap_list = []
    
    for i in range(num_query):
        # Get query info
        query_label = query_labels[i]
        query_cam = query_cam_ids[i]
        
        # Get sorted gallery
        sorted_gallery_labels = gallery_labels[indices[i]]
        sorted_gallery_cams = [gallery_cam_ids[idx] for idx in indices[i]]
        
        # Remove gallery samples from same camera (same image)
        valid_mask = np.array([
            gallery_label != query_label or gallery_cam != query_cam
            for gallery_label, gallery_cam in zip(sorted_gallery_labels, sorted_gallery_cams)
        ])
        
        # Identify correct matches
        matches = sorted_gallery_labels == query_label
        matches = matches & valid_mask
        
        if not np.any(matches):
            continue
        
        # CMC: at which rank is the first correct match?
        first_match_idx = np.where(matches)[0][0]
        cmc[first_match_idx:] += 1
        
        # Average Precision
        # AP = average of precision at each relevant item
        num_relevant = np.sum(matches)
        if num_relevant > 0:
            match_positions = np.where(matches)[0]
            precisions = [(idx + 1) / (pos + 1) for idx, pos in enumerate(match_positions)]
            ap = np.mean(precisions)
            ap_list.append(ap)
    
    # Normalize CMC
    cmc = cmc / num_query
    
    # Compute mAP
    mAP = np.mean(ap_list) if len(ap_list) > 0 else 0.0
    
    # Extract Rank-K accuracies
    rank_k = {}
    for k in top_k:
        if k <= len(cmc):
            rank_k[f'rank{k}'] = cmc[k-1]
        else:
            rank_k[f'rank{k}'] = cmc[-1]
    
    return cmc, mAP, rank_k


def evaluate_model(model, query_loader, gallery_loader, device, top_k=[1, 5, 10]):
    """
    Complete evaluation pipeline
    
    Args:
        model: Trained model
        query_loader: Query DataLoader
        gallery_loader: Gallery DataLoader
        device: Device to run on
        top_k: List of K for Rank-K
        
    Returns:
        metrics: Dictionary with evaluation metrics
    """
    print("Extracting query features...")
    query_features, query_labels, query_cams, query_paths = extract_features(
        model, query_loader, device
    )
    
    print("Extracting gallery features...")
    gallery_features, gallery_labels, gallery_cams, gallery_paths = extract_features(
        model, gallery_loader, device
    )
    
    print(f"Query: {len(query_features)} images")
    print(f"Gallery: {len(gallery_features)} images")
    
    # Compute distance matrix
    print("Computing distances...")
    dist_matrix = compute_distance_matrix(query_features, gallery_features, metric='euclidean')
    
    # Evaluate
    print("Computing metrics...")
    cmc, mAP, rank_k = evaluate_ranking(
        dist_matrix,
        query_labels,
        gallery_labels,
        query_cams,
        gallery_cams,
        top_k=top_k
    )
    
    # Prepare results
    metrics = {
        'mAP': mAP,
        'cmc': cmc,
        **rank_k
    }
    
    return metrics


def visualize_ranking(query_img, query_label, gallery_imgs, gallery_labels, 
                      distances, top_k=10, save_path=None):
    """
    Visualize top-K retrieved gallery images for a query
    
    Args:
        query_img: Query image (numpy array or PIL Image)
        query_label: Query vehicle ID
        gallery_imgs: List of gallery images
        gallery_labels: List of gallery labels
        distances: Distances from query to each gallery image
        top_k: Number of top results to show
        save_path: Path to save visualization (optional)
    """
    # Get top K results
    top_indices = np.argsort(distances)[:top_k]
    
    # Create figure
    fig, axes = plt.subplots(2, top_k // 2 + 1, figsize=(15, 5))
    
    # Show query
    axes[0, 0].imshow(query_img)
    axes[0, 0].set_title(f"Query\nID: {query_label}", fontsize=10, weight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')
    
    # Show top K gallery results
    for i, idx in enumerate(top_indices):
        row = i // (top_k // 2)
        col = (i % (top_k // 2)) + 1
        
        axes[row, col].imshow(gallery_imgs[idx])
        
        # Color border based on correctness
        is_correct = gallery_labels[idx] == query_label
        border_color = 'green' if is_correct else 'red'
        
        axes[row, col].set_title(
            f"Rank {i+1}\nID: {gallery_labels[idx]}\nDist: {distances[idx]:.3f}",
            fontsize=8,
            color=border_color
        )
        axes[row, col].axis('off')
        
        # Add border
        for spine in axes[row, col].spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_cmc_curve(cmc, top_k=50, save_path=None):
    """
    Plot CMC (Cumulative Matching Characteristics) curve
    
    Args:
        cmc: CMC array
        top_k: Number of ranks to plot
        save_path: Path to save plot
    """
    plt.figure(figsize=(10, 6))
    
    ranks = np.arange(1, min(top_k, len(cmc)) + 1)
    cmc_values = cmc[:top_k]
    
    plt.plot(ranks, cmc_values, marker='o', markersize=4)
    plt.xlabel('Rank', fontsize=12)
    plt.ylabel('Matching Rate', fontsize=12)
    plt.title('Cumulative Matching Characteristics (CMC)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, top_k)
    plt.ylim(0, 1.0)
    
    # Add annotations for key ranks
    for k in [1, 5, 10, 20]:
        if k <= len(cmc_values):
            plt.annotate(
                f'{cmc[k-1]:.2%}',
                xy=(k, cmc[k-1]),
                xytext=(k+2, cmc[k-1]-0.05),
                fontsize=9
            )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def save_results(metrics, save_path):
    """Save evaluation results to file"""
    with open(save_path, 'w') as f:
        f.write("Vehicle Re-Identification Evaluation Results\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"mAP: {metrics['mAP']:.4f} ({metrics['mAP']:.2%})\n\n")
        
        f.write("Rank-K Accuracy:\n")
        for key, value in metrics.items():
            if key.startswith('rank'):
                k = key.replace('rank', '')
                f.write(f"  Rank-{k}: {value:.4f} ({value:.2%})\n")


if __name__ == "__main__":
    # Test evaluation
    from config import Config
    from model import build_model
    from dataset import create_dataloaders
    
    config = Config()
    config.BATCH_SIZE = 64
    
    # Load model
    model = build_model(config)
    
    # Load checkpoint if exists
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {checkpoint_path}")
    
    # Create dataloaders
    _, query_loader, gallery_loader = create_dataloaders(config)
    
    # Evaluate
    metrics = evaluate_model(model, query_loader, gallery_loader, config.DEVICE)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"mAP: {metrics['mAP']:.2%}")
    for key, value in metrics.items():
        if key.startswith('rank'):
            k = key.replace('rank', '')
            print(f"Rank-{k}: {value:.2%}")
    
    # Plot CMC
    plot_cmc_curve(metrics['cmc'], top_k=50)
