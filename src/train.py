"""
Training script for Vehicle Re-identification
"""
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import time
from datetime import datetime

from config import Config
from model import build_model
from dataset import create_dataloaders, TripletDataset, get_transforms
from loss import TripletLoss, HardTripletLoss
from evaluate import evaluate_model


class Trainer:
    """
    Trainer class for vehicle re-identification
    """
    
    def __init__(self, config):
        """
        Args:
            config: Configuration object
        """
        self.config = config
        self.device = config.DEVICE
        
        # Create directories
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(config.LOG_DIR, exist_ok=True)
        os.makedirs(config.RESULT_DIR, exist_ok=True)
        
        # Setup model
        self.model = build_model(config)
        print(f"Model: {config.MODEL_NAME}")
        print(f"Device: {self.device}")
        
        # Setup loss
        self.criterion = TripletLoss(margin=config.TRIPLET_MARGIN)
        
        # Setup optimizer
        if config.OPTIMIZER == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY
            )
        elif config.OPTIMIZER == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=config.LEARNING_RATE,
                momentum=0.9,
                weight_decay=config.WEIGHT_DECAY
            )
        
        # Setup scheduler
        if config.LR_SCHEDULER == 'step':
            self.scheduler = StepLR(
                self.optimizer,
                step_size=config.STEP_SIZE,
                gamma=config.GAMMA
            )
        elif config.LR_SCHEDULER == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config.NUM_EPOCHS
            )
        elif config.LR_SCHEDULER == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.1,
                patience=10
            )
        
        # Training history
        self.history = {
            'train_loss': [],
            'rank1': [],
            'rank5': [],
            'mAP': []
        }
        
        self.start_epoch = 0
        self.best_rank1 = 0.0
        
        # Resume from checkpoint if specified
        if config.RESUME_CHECKPOINT and os.path.exists(config.RESUME_CHECKPOINT):
            self.load_checkpoint(config.RESUME_CHECKPOINT)
    
    def train_epoch(self, train_loader, epoch):
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            avg_loss: Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, batch in enumerate(pbar):
            # Get triplets
            anchor_img = batch['anchor'].to(self.device)
            positive_img = batch['positive'].to(self.device)
            negative_img = batch['negative'].to(self.device)
            
            # Forward pass
            anchor_embed = self.model(anchor_img)
            positive_embed = self.model(positive_img)
            negative_embed = self.model(negative_img)
            
            # Compute loss
            loss = self.criterion(anchor_embed, positive_embed, negative_embed)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss/(batch_idx+1):.4f}'
            })
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def train(self, train_loader, query_loader, gallery_loader):
        """
        Main training loop
        
        Args:
            train_loader: Training data loader
            query_loader: Query data loader for evaluation
            gallery_loader: Gallery data loader for evaluation
        """
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        
        for epoch in range(self.start_epoch, self.config.NUM_EPOCHS):
            epoch_start = time.time()
            
            # Train one epoch
            avg_loss = self.train_epoch(train_loader, epoch + 1)
            self.history['train_loss'].append(avg_loss)
            
            # Update learning rate
            if isinstance(self.scheduler, ReduceLROnPlateau):
                # Update based on rank1 if using plateau scheduler
                if len(self.history['rank1']) > 0:
                    self.scheduler.step(self.history['rank1'][-1])
            else:
                self.scheduler.step()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Evaluate
            if (epoch + 1) % self.config.EVAL_INTERVAL == 0:
                print("\nEvaluating...")
                metrics = evaluate_model(
                    self.model,
                    query_loader,
                    gallery_loader,
                    self.device,
                    top_k=self.config.TOP_K
                )
                
                rank1 = metrics['rank1']
                rank5 = metrics['rank5']
                mAP = metrics['mAP']
                
                self.history['rank1'].append(rank1)
                self.history['rank5'].append(rank5)
                self.history['mAP'].append(mAP)
                
                print(f"\nRank-1: {rank1:.2%} | Rank-5: {rank5:.2%} | mAP: {mAP:.2%}")
                
                # Save best model
                if rank1 > self.best_rank1:
                    self.best_rank1 = rank1
                    self.save_checkpoint(epoch + 1, is_best=True)
                    print(f"New best Rank-1: {rank1:.2%}")
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_checkpoint(epoch + 1, is_best=False)
            
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Time: {epoch_time:.2f}s")
            print("-" * 60)
        
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best Rank-1: {self.best_rank1:.2%}")
        print("="*60)
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save model checkpoint
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_rank1': self.best_rank1,
            'history': self.history,
            'config': self.config
        }
        
        if is_best:
            path = os.path.join(self.config.CHECKPOINT_DIR, 'best_model.pth')
        else:
            path = os.path.join(self.config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model from checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint['epoch']
        self.best_rank1 = checkpoint['best_rank1']
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from epoch {self.start_epoch}")
        print(f"Best Rank-1: {self.best_rank1:.2%}")


def main():
    """Main training function"""
    # Load config
    config = Config()
    
    print("Configuration:")
    print(config)
    print("\n")
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, query_loader, gallery_loader = create_dataloaders(config)
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Query samples: {len(query_loader.dataset)}")
    print(f"Gallery samples: {len(gallery_loader.dataset)}\n")
    
    # Create trainer
    trainer = Trainer(config)
    
    # Start training
    trainer.train(train_loader, query_loader, gallery_loader)


if __name__ == "__main__":
    main()
