# Quick Start Guide

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Download VeRi dataset:**

Using Python:
```python
import kagglehub
path = kagglehub.dataset_download("abhyudaya12/veri-vehicle-re-identification-dataset")
```

Or clone from GitHub:
```bash
git clone https://github.com/VehicleReId/VeRidataset.git
```

3. **Update dataset path in config:**
Edit `src/config.py` and set `DATASET_ROOT` to your dataset location.

## Training

### Using Python script:
```bash
cd src
python train.py
```

### Using Jupyter Notebook:
Open `notebooks/vehicle_reid_complete.ipynb` and run all cells.

## Evaluation

```bash
cd src
python evaluate.py
```

## Project Structure

```
VehicleReID_Project/
├── src/
│   ├── config.py          # Configuration settings
│   ├── model.py           # CNN feature extractor
│   ├── dataset.py         # Dataset loaders
│   ├── loss.py            # Triplet loss
│   ├── train.py           # Training script
│   ├── evaluate.py        # Evaluation metrics
│   └── utils.py           # Utilities
├── notebooks/
│   └── vehicle_reid_complete.ipynb  # Complete workflow
├── models/                # Saved checkpoints
├── data/                  # Dataset location
├── requirements.txt       # Dependencies
└── README.md
```

## Key Features

- ✓ ResNet-50 feature extractor
- ✓ Triplet loss for metric learning
- ✓ Data augmentation (flip, color jitter, random erasing)
- ✓ Rank-1, Rank-5, Rank-10 evaluation
- ✓ Mean Average Precision (mAP)
- ✓ Query-gallery matching
- ✓ CMC curve visualization

## Configuration

Edit `src/config.py` to customize:
- Model architecture (ResNet-50, ResNet-101, EfficientNet)
- Batch size, learning rate, epochs
- Triplet margin
- Image size
- Data augmentation

## Expected Results

With default settings after 100 epochs:
- Rank-1: 70-80%
- Rank-5: 85-90%
- mAP: 60-70%

## Tips

1. **GPU recommended**: Training on CPU will be very slow
2. **Start small**: Test with fewer epochs first (e.g., 10)
3. **Monitor training**: Check loss curves for overfitting
4. **Experiment**: Try different backbones and hyperparameters

## Troubleshooting

**Out of memory?**
- Reduce batch size in config
- Use smaller model (ResNet-34)

**Low accuracy?**
- Train for more epochs
- Increase learning rate
- Try hard triplet mining

**Dataset not found?**
- Verify dataset path in config
- Run: `python -c "from utils import verify_dataset; verify_dataset('./data/VeRi')"`
