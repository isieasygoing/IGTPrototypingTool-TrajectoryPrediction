#!/usr/bin/env python3
"""
LSTM Trajectory Prediction Model Training Script

This script trains an LSTM model to predict future surgical instrument positions.

Usage:
    python train_trajectory_lstm.py --epochs 100 --batch_size 32 --learning_rate 0.001
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import argparse
import os
from pathlib import Path
import matplotlib.pyplot as plt
import time


class TrajectoryLSTM(nn.Module):
    """LSTM model for trajectory prediction"""

    def __init__(self, input_size=7, hidden_size_1=128, hidden_size_2=64,
                 prediction_steps=5, dropout=0.2):
        """
        Args:
            input_size: Number of features (x, y, z, qx, qy, qz, qw)
            hidden_size_1: Size of first LSTM layer
            hidden_size_2: Size of second LSTM layer
            prediction_steps: Number of timesteps to predict
            dropout: Dropout rate for regularization
        """
        super(TrajectoryLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.prediction_steps = prediction_steps

        # LSTM layers
        self.lstm1 = nn.LSTM(input_size, hidden_size_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size_2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, prediction_steps * input_size)

    def forward(self, x):
        """
        Args:
            x: Input tensor [batch, sequence_length, input_size]
        Returns:
            predictions: [batch, prediction_steps, input_size]
        """
        # LSTM layers
        out, _ = self.lstm1(x)
        out = self.dropout1(out)

        out, _ = self.lstm2(out)
        out = self.dropout2(out)

        # Use last timestep output
        out = out[:, -1, :]

        # Fully connected layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        # Reshape to [batch, prediction_steps, input_size]
        batch_size = x.size(0)
        predictions = out.view(batch_size, self.prediction_steps, self.input_size)

        return predictions


def load_data(data_dir):
    """Load preprocessed training data"""
    print(f"\nLoading data from {data_dir}...")

    X_train = np.load(Path(data_dir) / 'X_train.npy')
    y_train = np.load(Path(data_dir) / 'y_train.npy')
    X_val = np.load(Path(data_dir) / 'X_val.npy')
    y_val = np.load(Path(data_dir) / 'y_val.npy')

    print(f"  Training: X={X_train.shape}, y={y_train.shape}")
    print(f"  Validation: X={X_val.shape}, y={y_val.shape}")

    return X_train, y_train, X_val, y_val


def create_dataloaders(X_train, y_train, X_val, y_val, batch_size):
    """Create PyTorch DataLoaders"""
    print(f"\nCreating DataLoaders (batch_size={batch_size})...")

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val)

    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0

    for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # Check for NaN in input data
        if torch.isnan(X_batch).any() or torch.isnan(y_batch).any():
            print(f"  Warning: NaN detected in batch {batch_idx}, skipping...")
            continue

        # Forward pass
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        # Check for NaN loss
        if torch.isnan(loss):
            print(f"  Warning: NaN loss in batch {batch_idx}, skipping...")
            continue

        # Backward pass
        loss.backward()

        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            total_loss += loss.item()

    avg_loss = total_loss / len(val_loader)
    return avg_loss


def plot_training_curves(train_losses, val_losses, save_path):
    """Plot training and validation loss curves"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    # Mark best epoch
    best_epoch = np.argmin(val_losses) + 1
    best_val_loss = val_losses[best_epoch - 1]
    plt.scatter([best_epoch], [best_val_loss], color='red', s=100, zorder=5)
    plt.annotate(f'Best: {best_val_loss:.6f}',
                xy=(best_epoch, best_val_loss),
                xytext=(10, 10), textcoords='offset points',
                fontsize=10, color='red',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"  Saved training curves to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train LSTM trajectory prediction model')
    parser.add_argument('--data_dir', type=str, default='../data',
                       help='Directory containing preprocessed data')
    parser.add_argument('--output_dir', type=str, default='../models',
                       help='Directory to save trained model')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--hidden_size_1', type=int, default=128,
                       help='First LSTM layer size')
    parser.add_argument('--hidden_size_2', type=int, default=64,
                       help='Second LSTM layer size')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate')
    parser.add_argument('--prediction_steps', type=int, default=5,
                       help='Number of timesteps to predict')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps')
    print(f"\nUsing device: {device}")

    # Load data
    X_train, y_train, X_val, y_val = load_data(args.data_dir)

    # Get dimensions
    sequence_length = X_train.shape[1]
    input_size = X_train.shape[2]
    prediction_steps = y_train.shape[1]

    print(f"\nData dimensions:")
    print(f"  Sequence length: {sequence_length}")
    print(f"  Input features: {input_size}")
    print(f"  Prediction steps: {prediction_steps}")

    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, args.batch_size
    )

    # Create model
    print(f"\nCreating model...")
    model = TrajectoryLSTM(
        input_size=input_size,
        hidden_size_1=args.hidden_size_1,
        hidden_size_2=args.hidden_size_2,
        prediction_steps=prediction_steps,
        dropout=args.dropout
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print("-" * 80)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = 0

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_loss = validate(model, val_loader, criterion, device)

        # Update scheduler
        scheduler.step(val_loss)

        # Save losses
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            model_path = Path(args.output_dir) / 'best_trajectory_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': {
                    'input_size': input_size,
                    'hidden_size_1': args.hidden_size_1,
                    'hidden_size_2': args.hidden_size_2,
                    'prediction_steps': prediction_steps,
                    'dropout': args.dropout,
                    'sequence_length': sequence_length,
                }
            }, model_path)

        # Print progress
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | "
              f"Time: {epoch_time:.1f}s | "
              f"{'✓ BEST' if val_loss == best_val_loss else ''}")

    total_time = time.time() - start_time

    print("-" * 80)
    print(f"\nTraining complete!")
    print(f"  Total time: {total_time/60:.1f} minutes")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Best validation loss: {best_val_loss:.6f}")
    print(f"  Model saved to: {args.output_dir}/best_trajectory_model.pth")

    # Plot training curves
    curves_path = Path(args.output_dir) / 'training_curves.png'
    plot_training_curves(train_losses, val_losses, curves_path)

    print(f"\nNext step: Export to ONNX with:")
    print(f"   python export_to_onnx.py --model {args.output_dir}/best_trajectory_model.pth")


if __name__ == "__main__":
    main()

