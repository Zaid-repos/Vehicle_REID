# Vehicle Re-Identification Project - Complete Implementation Guide

## 📋 Project Overview

A complete deep learning system for **Vehicle Re-Identification Across Cameras** using PyTorch. This project implements state-of-the-art metric learning techniques to track vehicles across multiple camera views.

## 🎯 Objectives Achieved

✅ **CNN Feature Extraction** - ResNet-50 backbone with custom embedding head  
✅ **Triplet Loss** - Metric learning for similarity comparison  
✅ **Hard Negative Mining** - Automatic selection of challenging examples  
✅ **Rank-K Evaluation** - Rank-1, Rank-5, Rank-10 accuracy metrics  
✅ **Mean Average Precision** - Standard re-identification metric  
✅ **Query-Gallery Matching** - Real-world vehicle retrieval scenario  
✅ **Viewpoint Invariance** - Handles different camera angles  
✅ **Data Augmentation** - Color jitter, random flip, random erasing  

## 📁 Complete Project Structure

```
VehicleReID_Project/
│
├── src/                           # Source code
│   ├── __init__.py               # Package initialization
│   ├── config.py                 # Configuration settings
│   ├── dataset.py                # Dataset loaders & triplet sampling
│   ├── model.py                  # CNN feature extractor (ResNet)
│   ├── loss.py                   # Triplet & contrastive losses
│   ├── train.py                  # Training pipeline
│   ├── evaluate.py               # Evaluation with Rank-K & mAP
│   ├── inference.py              # Inference engine for deployment
│   ├── utils.py                  # Utility functions
│   └── README.md                 # Source code documentation
│
├── notebooks/                     # Jupyter notebooks
│   ├── 3rd_sem_project.ipynb     # Original notebook
│   └── vehicle_reid_complete.ipynb  # Complete workflow
│
├── models/                        # Model checkpoints
│   └── checkpoints/              # Training checkpoints
│
├── data/                          # Dataset directory
│   └── VeRi/                     # VeRi dataset
│       ├── image_train/          # Training images
│       ├── image_query/          # Query images
│       └── image_test/           # Gallery images
│
├── logs/                          # Training logs
├── results/                       # Evaluation results
├── images/                        # Project images
│
├── requirements.txt               # Python dependencies
├── README.md                      # Main documentation
├── QUICKSTART.md                  # Quick start guide
└── .gitignore                    # Git ignore file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- OpenCV, scikit-learn, matplotlib
- tqdm, Pillow, numpy
- kagglehub (for dataset download)

### 2. Download VeRi Dataset

**Option A - Using Kaggle (Recommended):**
```python
import kagglehub
path = kagglehub.dataset_download("abhyudaya12/veri-vehicle-re-identification-dataset")
```

**Option B - Using Git:**
```bash
git clone https://github.com/VehicleReId/VeRidataset.git
```

### 3. Configure & Train

```python
# Update dataset path in src/config.py
DATASET_ROOT = "./data/VeRi"

# Train model
cd src
python train.py
```

### 4. Evaluate

```python
cd src
python evaluate.py
```

## 🏗️ Architecture Details

### Feature Extractor (model.py)
```
Input Image (3 x 256 x 256)
    ↓
ResNet-50 Backbone (pretrained)
    ↓
Global Average Pooling
    ↓
BatchNorm (2048-dim)
    ↓
FC Layer (512-dim embedding)
    ↓
L2 Normalization
    ↓
Output Embedding (512-dim, unit norm)
```

### Triplet Loss (loss.py)
```
Loss = max(d(anchor, positive) - d(anchor, negative) + margin, 0)

where:
- d = Euclidean distance
- margin = 0.3 (default)
```

### Training Pipeline (train.py)
1. Sample triplets (anchor, positive, negative)
2. Extract embeddings
3. Compute triplet loss
4. Backpropagation & optimization
5. Periodic evaluation
6. Save best model

### Evaluation Metrics (evaluate.py)
- **Rank-K Accuracy**: % of queries with correct match in top-K
- **mAP**: Mean Average Precision across all queries
- **CMC Curve**: Cumulative Matching Characteristics

## 📊 Expected Performance

With default settings (100 epochs):

| Metric | Expected Value |
|--------|----------------|
| Rank-1 | 70-80% |
| Rank-5 | 85-90% |
| Rank-10 | 90-95% |
| mAP | 60-70% |

## 💻 Usage Examples

### Training

```python
from config import Config
from dataset import create_dataloaders
from train import Trainer

# Setup
config = Config()
config.DATASET_ROOT = "./data/VeRi"
config.NUM_EPOCHS = 50

# Create data loaders
train_loader, query_loader, gallery_loader = create_dataloaders(config)

# Train
trainer = Trainer(config)
trainer.train(train_loader, query_loader, gallery_loader)
```

### Evaluation

```python
from evaluate import evaluate_model
from model import build_model

# Load model
model = build_model(config)
checkpoint = torch.load('models/checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Evaluate
metrics = evaluate_model(model, query_loader, gallery_loader, device)
print(f"Rank-1: {metrics['rank1']:.2%}")
print(f"mAP: {metrics['mAP']:.2%}")
```

### Inference

```python
from inference import VehicleReIDInference

# Load trained model
inference = VehicleReIDInference('models/checkpoints/best_model.pth')

# Build gallery
inference.build_gallery('./data/VeRi/image_test')

# Search
results = inference.search('./query_image.jpg', top_k=10)

# Visualize
inference.visualize_results('./query_image.jpg', results)
```

## 🔧 Configuration Options

Edit `src/config.py` to customize:

```python
# Model
MODEL_NAME = "resnet50"  # or "resnet101", "efficientnet_b0"
EMBEDDING_DIM = 512
DROPOUT = 0.5

# Training
BATCH_SIZE = 32
NUM_EPOCHS = 100
LEARNING_RATE = 0.0003
TRIPLET_MARGIN = 0.3

# Data Augmentation
IMAGE_SIZE = (256, 256)
RANDOM_FLIP = True
COLOR_JITTER = True
RANDOM_ERASING_PROB = 0.5
```

## 📈 Monitoring Training

Training automatically saves:
- **Checkpoints**: `models/checkpoints/checkpoint_epoch_N.pth`
- **Best Model**: `models/checkpoints/best_model.pth`
- **Training curves**: Loss, Rank-1, mAP over time

Visualize with:
```python
from utils import plot_training_curves
plot_training_curves(trainer.history)
```

## 🎓 Key Concepts Implemented

### 1. Metric Learning
Learning an embedding space where:
- Similar vehicles (same ID) are close together
- Different vehicles are far apart

### 2. Triplet Sampling
For each anchor image:
- **Positive**: Different view of same vehicle
- **Negative**: Image of different vehicle

### 3. Hard Negative Mining
Automatically select:
- **Hard positive**: Most dissimilar same-vehicle image
- **Hard negative**: Most similar different-vehicle image

### 4. Re-identification Protocol
- **Query set**: Images to search for
- **Gallery set**: Database to search in
- **Evaluation**: Rank position of correct matches

## 🐛 Troubleshooting

### Out of Memory
```python
config.BATCH_SIZE = 16  # Reduce batch size
config.NUM_WORKERS = 2  # Reduce workers
```

### Low Accuracy
- Train for more epochs (100+)
- Use hard triplet mining
- Increase data augmentation
- Try different backbone

### Dataset Not Found
```python
from utils import verify_dataset
verify_dataset('./data/VeRi')
```

## 📚 References

1. **VeRi Dataset**: Liu et al. "Deep Relative Distance Learning"
2. **Triplet Loss**: Schroff et al. "FaceNet: A Unified Embedding"
3. **Vehicle Re-ID**: Zhou et al. "Cross-View GAN Based Vehicle Generation"

## 🤝 Contributing

This is a course project for 3rd Semester Computer Vision. Feel free to:
- Experiment with different architectures
- Try new loss functions
- Improve data augmentation
- Add multi-task learning

## 📝 License

Educational project for learning purposes.

## 👥 Authors

3rd Semester Computer Vision Project Team

---

**Happy Vehicle Re-Identification! 🚗🔍**
