# PROJECT 12: Vehicle Re-Identification Across Cameras

## Computer Vision Project

### Description
Track same vehicle across multiple camera views. Important for traffic monitoring and surveillance.

### Dataset
**VeRi Dataset (Vehicle Re-Identification)** (~2GB)
- Free Dataset Link: [VeRi Dataset](https://github.com/VehicleReId/VeRidataset) (Free, 50K images of 776 vehicles)

### Key ML/CV Objectives

- **Extract vehicle appearance features using CNN**
- **Implement triplet loss or contrastive loss**
- **Metric learning for similarity comparison**
- **Re-identification accuracy (Rank-1, Rank-5)**
- **Handle viewpoint and illumination changes**
- **Test on query-gallery matching scenario**

### Python Libraries
- PyTorch
- torchvision
- OpenCV
- scikit-learn

---

## Project Structure

```
VehicleReID_Project/
├── data/              # Dataset storage (VeRi dataset)
├── models/            # Trained model checkpoints
├── images/            # Project images and icons
├── notebooks/         # Jupyter notebooks for experiments
├── src/               # Source code (models, training, inference)
└── README.md          # Project documentation
```

## Getting Started

1. **Set up environment:**
   ```bash
   pip install torch torchvision opencv-python scikit-learn matplotlib pillow kagglehub
   ```

2. **Download dataset:**
   - Use the notebook in `notebooks/` folder
   - Dataset will be downloaded via Kaggle API

3. **Run the notebook:**
   - Open `notebooks/3rd_sem_project.ipynb`
   - Follow the cells to set up GPU, download data, and visualize samples

## Next Steps

- [ ] Implement CNN feature extractor (ResNet/EfficientNet)
- [ ] Design triplet loss training pipeline
- [ ] Create train/validation/test splits
- [ ] Implement query-gallery matching
- [ ] Evaluate with Rank-1 and Rank-5 metrics
- [ ] Handle data augmentation for viewpoint changes

---

**Course:** 3rd Semester Computer Vision Project  
**Date:** February 2026
