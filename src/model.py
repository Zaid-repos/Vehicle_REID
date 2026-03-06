"""
CNN-based feature extractor for vehicle re-identification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VehicleReIDModel(nn.Module):
    """
    CNN Feature Extractor for Vehicle Re-identification
    Uses pretrained CNN backbone (ResNet) with custom embedding head
    """
    
    def __init__(self, embedding_dim=512, model_name='resnet50', pretrained=True, dropout=0.5):
        """
        Args:
            embedding_dim: Dimension of output embedding vector
            model_name: Backbone architecture (resnet50, resnet101, etc.)
            pretrained: Whether to use ImageNet pretrained weights
            dropout: Dropout probability
        """
        super(VehicleReIDModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.model_name = model_name
        
        # Load backbone
        if model_name == 'resnet50':
            backbone = models.resnet50(pretrained=pretrained)
            self.feature_dim = 2048
        elif model_name == 'resnet101':
            backbone = models.resnet101(pretrained=pretrained)
            self.feature_dim = 2048
        elif model_name == 'resnet34':
            backbone = models.resnet34(pretrained=pretrained)
            self.feature_dim = 512
        elif model_name == 'efficientnet_b0':
            backbone = models.efficientnet_b0(pretrained=pretrained)
            self.feature_dim = 1280
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Extract feature extractor (remove classifier)
        if 'resnet' in model_name:
            self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # Remove avgpool and fc
        elif 'efficientnet' in model_name:
            self.backbone = backbone.features
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Bottleneck layer
        self.bottleneck = nn.BatchNorm1d(self.feature_dim)
        self.bottleneck.bias.requires_grad_(False)  # No bias for BN
        
        # Embedding layer
        self.fc_embed = nn.Linear(self.feature_dim, embedding_dim, bias=False)
        self.bn_embed = nn.BatchNorm1d(embedding_dim)
        self.bn_embed.bias.requires_grad_(False)
        
        # Dropout
        self.dropout = nn.Dropout(p=dropout)
        
        # Initialize weights
        self._init_fc()
    
    def _init_fc(self):
        """Initialize embedding layer weights"""
        nn.init.kaiming_normal_(self.fc_embed.weight, mode='fan_out')
        nn.init.constant_(self.bn_embed.weight, 1)
        nn.init.constant_(self.bn_embed.bias, 0)
    
    def forward(self, x, return_features=False):
        """
        Forward pass
        
        Args:
            x: Input images [batch_size, 3, H, W]
            return_features: If True, return both features and embeddings
            
        Returns:
            embeddings: L2-normalized embedding vectors [batch_size, embedding_dim]
        """
        # Extract features
        features = self.backbone(x)  # [batch_size, feature_dim, h, w]
        features = self.global_pool(features)  # [batch_size, feature_dim, 1, 1]
        features = features.view(features.size(0), -1)  # [batch_size, feature_dim]
        
        # Bottleneck
        features = self.bottleneck(features)
        
        # Embedding
        embeddings = self.fc_embed(features)
        embeddings = self.bn_embed(embeddings)
        
        # L2 normalization for metric learning
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        if return_features:
            return features, embeddings
        return embeddings
    
    def extract_features(self, x):
        """
        Extract features without embedding (for visualization)
        
        Args:
            x: Input images
            
        Returns:
            features: Raw features before embedding
        """
        features = self.backbone(x)
        features = self.global_pool(features)
        features = features.view(features.size(0), -1)
        return features


class VehicleReIDWithClassifier(VehicleReIDModel):
    """
    Extended model that includes a classification head
    Useful for pretraining with cross-entropy before metric learning
    """
    
    def __init__(self, num_classes, embedding_dim=512, model_name='resnet50', 
                 pretrained=True, dropout=0.5):
        """
        Args:
            num_classes: Number of vehicle IDs in training set
            embedding_dim: Dimension of embedding
            model_name: Backbone architecture
            pretrained: Use ImageNet pretrained weights
            dropout: Dropout probability
        """
        super().__init__(embedding_dim, model_name, pretrained, dropout)
        
        # Classification head
        self.classifier = nn.Linear(embedding_dim, num_classes)
        nn.init.normal_(self.classifier.weight, std=0.001)
        nn.init.constant_(self.classifier.bias, 0)
    
    def forward(self, x, return_logits=False):
        """
        Forward pass with optional classification
        
        Args:
            x: Input images
            return_logits: If True, return classification logits
            
        Returns:
            embeddings: L2-normalized embeddings
            logits (optional): Classification logits
        """
        embeddings = super().forward(x)
        
        if return_logits:
            logits = self.classifier(embeddings)
            return embeddings, logits
        
        return embeddings


def build_model(config, num_classes=None):
    """
    Build model based on configuration
    
    Args:
        config: Configuration object
        num_classes: Number of vehicle classes (for classification head)
        
    Returns:
        model: VehicleReID model
    """
    if num_classes is not None:
        model = VehicleReIDWithClassifier(
            num_classes=num_classes,
            embedding_dim=config.EMBEDDING_DIM,
            model_name=config.MODEL_NAME,
            pretrained=config.PRETRAINED,
            dropout=config.DROPOUT
        )
    else:
        model = VehicleReIDModel(
            embedding_dim=config.EMBEDDING_DIM,
            model_name=config.MODEL_NAME,
            pretrained=config.PRETRAINED,
            dropout=config.DROPOUT
        )
    
    return model.to(config.DEVICE)


if __name__ == "__main__":
    # Test model
    model = VehicleReIDModel(embedding_dim=512, model_name='resnet50')
    x = torch.randn(4, 3, 256, 256)
    
    embeddings = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding norm: {torch.norm(embeddings, dim=1)}")
