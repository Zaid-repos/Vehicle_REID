"""
Loss functions for vehicle re-identification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """
    Triplet loss for metric learning
    
    Loss = max(d(anchor, positive) - d(anchor, negative) + margin, 0)
    
    where d is the distance function (typically Euclidean)
    """
    
    def __init__(self, margin=0.3, distance='euclidean'):
        """
        Args:
            margin: Margin for triplet loss
            distance: Distance metric ('euclidean' or 'cosine')
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.distance = distance
    
    def forward(self, anchor, positive, negative):
        """
        Compute triplet loss
        
        Args:
            anchor: Anchor embeddings [batch_size, embedding_dim]
            positive: Positive embeddings [batch_size, embedding_dim]
            negative: Negative embeddings [batch_size, embedding_dim]
            
        Returns:
            loss: Triplet loss value
        """
        if self.distance == 'euclidean':
            # Euclidean distance
            pos_dist = F.pairwise_distance(anchor, positive, p=2)
            neg_dist = F.pairwise_distance(anchor, negative, p=2)
        elif self.distance == 'cosine':
            # Cosine distance (1 - cosine similarity)
            pos_dist = 1 - F.cosine_similarity(anchor, positive)
            neg_dist = 1 - F.cosine_similarity(anchor, negative)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance}")
        
        # Triplet loss with margin
        loss = F.relu(pos_dist - neg_dist + self.margin)
        
        return loss.mean()
    
    def get_distance(self, anchor, positive):
        """Helper to compute distance between two embeddings"""
        if self.distance == 'euclidean':
            return F.pairwise_distance(anchor, positive, p=2)
        else:
            return 1 - F.cosine_similarity(anchor, positive)


class HardTripletLoss(nn.Module):
    """
    Hard triplet loss - automatically mines hard triplets in batch
    
    For each anchor:
    - Hard positive: most dissimilar positive example
    - Hard negative: most similar negative example
    """
    
    def __init__(self, margin=0.3, distance='euclidean'):
        super(HardTripletLoss, self).__init__()
        self.margin = margin
        self.distance = distance
    
    def forward(self, embeddings, labels):
        """
        Compute hard triplet loss
        
        Args:
            embeddings: Embedding vectors [batch_size, embedding_dim]
            labels: Class labels [batch_size]
            
        Returns:
            loss: Hard triplet loss
        """
        # Compute pairwise distances
        if self.distance == 'euclidean':
            # Pairwise squared distances
            dist_matrix = torch.cdist(embeddings, embeddings, p=2)
        else:
            # Cosine distance
            sim_matrix = torch.mm(embeddings, embeddings.t())
            dist_matrix = 1 - sim_matrix
        
        # Create mask for positive and negative pairs
        labels = labels.unsqueeze(0)
        mask_pos = labels == labels.t()  # Same ID
        mask_neg = labels != labels.t()  # Different ID
        
        # Set diagonal to very large value (same image)
        mask_pos.fill_diagonal_(False)
        
        # For each anchor, find hardest positive and hardest negative
        batch_size = embeddings.size(0)
        
        # Hardest positive: max distance among positives
        dist_ap = []
        for i in range(batch_size):
            pos_dists = dist_matrix[i][mask_pos[i]]
            if len(pos_dists) > 0:
                dist_ap.append(pos_dists.max())
            else:
                dist_ap.append(torch.tensor(0.0).to(embeddings.device))
        dist_ap = torch.stack(dist_ap)
        
        # Hardest negative: min distance among negatives  
        dist_an = []
        for i in range(batch_size):
            neg_dists = dist_matrix[i][mask_neg[i]]
            if len(neg_dists) > 0:
                dist_an.append(neg_dists.min())
            else:
                dist_an.append(torch.tensor(float('inf')).to(embeddings.device))
        dist_an = torch.stack(dist_an)
        
        # Triplet loss
        loss = F.relu(dist_ap - dist_an + self.margin)
        
        return loss.mean()


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for pairs
    
    Loss = (1 - y) * d^2 + y * max(margin - d, 0)^2
    
    where y=0 for positive pairs (same vehicle), y=1 for negative pairs
    """
    
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    
    def forward(self, embedding1, embedding2, label):
        """
        Args:
            embedding1: First embedding [batch_size, embedding_dim]
            embedding2: Second embedding [batch_size, embedding_dim]
            label: 0 for same vehicle, 1 for different vehicles
            
        Returns:
            loss: Contrastive loss
        """
        dist = F.pairwise_distance(embedding1, embedding2, p=2)
        
        loss_pos = (1 - label) * torch.pow(dist, 2)
        loss_neg = label * torch.pow(torch.clamp(self.margin - dist, min=0.0), 2)
        
        loss = loss_pos + loss_neg
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined loss: Triplet Loss + Cross Entropy (for classification)
    """
    
    def __init__(self, margin=0.3, lambda_triplet=1.0, lambda_ce=1.0):
        """
        Args:
            margin: Margin for triplet loss
            lambda_triplet: Weight for triplet loss
            lambda_ce: Weight for cross entropy loss
        """
        super(CombinedLoss, self).__init__()
        self.triplet_loss = TripletLoss(margin=margin)
        self.ce_loss = nn.CrossEntropyLoss()
        self.lambda_triplet = lambda_triplet
        self.lambda_ce = lambda_ce
    
    def forward(self, anchor, positive, negative, logits=None, labels=None):
        """
        Compute combined loss
        
        Args:
            anchor, positive, negative: Embeddings for triplet loss
            logits: Classification logits (optional)
            labels: Ground truth labels (optional)
            
        Returns:
            total_loss, triplet_loss, ce_loss
        """
        # Triplet loss
        loss_triplet = self.triplet_loss(anchor, positive, negative)
        
        # Classification loss
        if logits is not None and labels is not None:
            loss_ce = self.ce_loss(logits, labels)
            total_loss = self.lambda_triplet * loss_triplet + self.lambda_ce * loss_ce
            return total_loss, loss_triplet, loss_ce
        else:
            return loss_triplet, loss_triplet, torch.tensor(0.0)


class CenterLoss(nn.Module):
    """
    Center Loss: learns a center for each class and minimizes 
    distance between features and their class centers
    """
    
    def __init__(self, num_classes, feat_dim, device):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.device = device
        
        # Initialize centers
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim).to(device))
    
    def forward(self, features, labels):
        """
        Args:
            features: Feature vectors [batch_size, feat_dim]
            labels: Ground truth labels [batch_size]
            
        Returns:
            loss: Center loss
        """
        batch_size = features.size(0)
        
        # Compute distances to centers
        centers_batch = self.centers.index_select(0, labels.long())
        loss = F.mse_loss(features, centers_batch)
        
        return loss


if __name__ == "__main__":
    # Test triplet loss
    batch_size = 8
    embedding_dim = 512
    
    anchor = F.normalize(torch.randn(batch_size, embedding_dim), dim=1)
    positive = F.normalize(torch.randn(batch_size, embedding_dim), dim=1)
    negative = F.normalize(torch.randn(batch_size, embedding_dim), dim=1)
    
    triplet_loss = TripletLoss(margin=0.3)
    loss = triplet_loss(anchor, positive, negative)
    
    print(f"Triplet Loss: {loss.item():.4f}")
    
    # Test hard triplet loss
    embeddings = F.normalize(torch.randn(16, embedding_dim), dim=1)
    labels = torch.randint(0, 4, (16,))
    
    hard_loss = HardTripletLoss(margin=0.3)
    loss = hard_loss(embeddings, labels)
    
    print(f"Hard Triplet Loss: {loss.item():.4f}")
