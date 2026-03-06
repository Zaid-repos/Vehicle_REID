"""
Configuration file for Vehicle Re-identification Project
"""
import torch

class Config:
    # Dataset paths
    DATASET_ROOT = "./data/VeRi"  # Update after downloading
    TRAIN_DIR = "image_train"
    QUERY_DIR = "image_query"
    GALLERY_DIR = "image_test"
    
    # Model configuration
    MODEL_NAME = "resnet50"  # Options: resnet50, resnet101, efficientnet_b0
    EMBEDDING_DIM = 512  # Feature vector dimension
    PRETRAINED = True
    DROPOUT = 0.5
    
    # Training hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 5e-4
    
    # Triplet loss parameters
    TRIPLET_MARGIN = 0.3
    TRIPLETS_PER_BATCH = 4  # Number of images per vehicle ID in batch
    
    # Optimizer and scheduler
    OPTIMIZER = "adam"  # Options: adam, sgd
    LR_SCHEDULER = "step"  # Options: step, cosine, plateau
    STEP_SIZE = 40
    GAMMA = 0.1
    
    # Data augmentation
    IMAGE_SIZE = (256, 256)
    RANDOM_ERASING_PROB = 0.5
    COLOR_JITTER = True
    RANDOM_FLIP = True
    
    # Hardware
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Evaluation
    EVAL_INTERVAL = 5  # Evaluate every N epochs
    SAVE_INTERVAL = 10  # Save checkpoint every N epochs
    TOP_K = [1, 5, 10]  # Rank-K for evaluation
    
    # Paths
    CHECKPOINT_DIR = "./models/checkpoints"
    LOG_DIR = "./logs"
    RESULT_DIR = "./results"
    
    # Resume training
    RESUME_CHECKPOINT = None  # Path to checkpoint file or None
    
    def __repr__(self):
        return "\n".join([f"{k}: {v}" for k, v in self.__dict__.items() if not k.startswith("_")])
