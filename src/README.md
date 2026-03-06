# VehicleReID_Project Source Code

This directory contains all the source code for the Vehicle Re-identification project.

## Files

- **config.py**: Configuration settings for training and evaluation
- **dataset.py**: Dataset loader for VeRi dataset and triplet sampling
- **model.py**: CNN feature extractor based on ResNet
- **loss.py**: Triplet loss and other loss functions
- **train.py**: Training script with checkpointing
- **evaluate.py**: Evaluation with Rank-K accuracy and mAP
- **utils.py**: Utility functions and helpers

## Quick Start

```python
# Train model
python train.py

# Evaluate model
python evaluate.py
```

## Module Descriptions

### config.py
Contains all hyperparameters and paths:
- Model architecture settings
- Training hyperparameters
- Data augmentation settings
- Triplet loss parameters

### dataset.py
Implements:
- VeRiDataset: Standard dataset loader
- TripletDataset: Returns triplets for training
- Data augmentation transforms

### model.py
CNN feature extractor:
- ResNet-50/101 backbone (pretrained on ImageNet)
- Custom embedding head
- L2 normalization for metric learning

### loss.py
Loss functions:
- TripletLoss: Standard triplet loss
- HardTripletLoss: Automatic hard negative mining
- ContrastiveLoss: Pairwise contrastive loss

### train.py
Training pipeline:
- Triplet sampling
- Periodic evaluation
- Checkpoint saving
- Learning rate scheduling

### evaluate.py
Evaluation metrics:
- Rank-1, Rank-5, Rank-10 accuracy
- Mean Average Precision (mAP)
- CMC curve visualization
- Query-gallery matching

### utils.py
Helper functions:
- Visualization tools
- Dataset verification
- Training curve plotting
