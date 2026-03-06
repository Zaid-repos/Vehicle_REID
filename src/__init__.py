"""
Vehicle Re-Identification Project
Author: 3rd Semester CV Project
Description: Deep learning system for tracking vehicles across multiple cameras
"""

__version__ = "1.0.0"

from .config import Config
from .model import VehicleReIDModel, build_model
from .dataset import VeRiDataset, TripletDataset, create_dataloaders
from .loss import TripletLoss, HardTripletLoss, ContrastiveLoss
from .train import Trainer
from .evaluate import evaluate_model, extract_features

__all__ = [
    'Config',
    'VehicleReIDModel',
    'build_model',
    'VeRiDataset',
    'TripletDataset',
    'create_dataloaders',
    'TripletLoss',
    'HardTripletLoss',
    'ContrastiveLoss',
    'Trainer',
    'evaluate_model',
    'extract_features',
]
