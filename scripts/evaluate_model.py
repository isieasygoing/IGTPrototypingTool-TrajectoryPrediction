#!/usr/bin/env python3
"""
Evaluate Trajectory Prediction Model

This script evaluates the trained model on test data and generates visualizations.

Usage:
    python evaluate_model.py --model ../models/best_trajectory_model.pth
"""

import torch
import torch.nn as nn
import numpy as np
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


class TrajectoryLSTM(nn.Module):
    """LSTM model for trajectory prediction"""

    def __init__(self, input_size=7, hidden_size_1=128, hidden_size_2=64,
                 prediction_steps=5, dropout=0.2):
        super(TrajectoryLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.prediction_steps = prediction_steps

        self.lstm1 = nn.LSTM(input_size, hidden_size_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size_2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, prediction_steps * input_size)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)

        out, _ = self.lstm2(out)
        out = self.dropout2(out)

        out = out[:, -1, :]

        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        batch_size = x.size(0)
        predictions = out.view(batch_size, self.prediction_steps, self.input_size)

        return predictions


def load_model(model_path):
    """Load trained model"""
    print(f"\nLoading model from {model_path}...")

    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['config']

    model = TrajectoryLSTM(
        input_size=config['input_size'],
        hidden_size_1=config['hidden_size_1'],
        hidden_size_2=config['hidden_size_2'],
        prediction_steps=config['prediction_steps'],
        dropout=config['dropout']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded (epoch {checkpoint['epoch']}, val_loss: {checkpoint['val_loss']:.6f})")

    return model, config


def load_test_data(data_dir):
    """Load test data"""
    print(f"\nLoading test data from {data_dir}...")

    X_test = np.load(Path(data_dir) / 'X_test.npy')
    y_test = np.load(Path(data_dir) / 'y_test.npy')

    print(f"  Test data: X={X_test.shape}, y={y_test.shape}")

    return X_test, y_test


def compute_metrics(predictions, targets):
    """Compute evaluation metrics"""
    print(f"\nComputing metrics...")

    # Mean Squared Error
    mse = np.mean((predictions - targets) ** 2)

    # Root Mean Squared Error
    rmse = np.sqrt(mse)

    # Mean Absolute Error
    mae = np.mean(np.abs(predictions - targets))

    # Average Displacement Error (ADE) - position only (x, y, z)
    position_pred = predictions[:, :, :3]
    position_true = targets[:, :, :3]
    displacement = np.sqrt(np.sum((position_pred - position_true) ** 2, axis=2))
    ade = np.mean(displacement)

    # Final Displacement Error (FDE) - last timestep position
    final_displacement = np.sqrt(np.sum((position_pred[:, -1, :] - position_true[:, -1, :]) ** 2, axis=1))
    fde = np.mean(final_displacement)

    # Per-timestep errors
    timestep_errors = np.mean(displacement, axis=0)

    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'ade': ade,
        'fde': fde,
        'timestep_errors': timestep_errors
    }

    return metrics


def print_metrics(metrics):
    """Print metrics in a nice format"""
    print(f"\n{'='*60}")
    print(f"{'EVALUATION METRICS':^60}")
    print(f"{'='*60}")
    print(f"  Mean Squared Error (MSE):       {metrics['mse']:.6f}")
    print(f"  Root Mean Squared Error (RMSE): {metrics['rmse']:.6f}")
    print(f"  Mean Absolute Error (MAE):      {metrics['mae']:.6f}")
    print(f"  Average Displacement Error:     {metrics['ade']:.3f} (normalized)")
    print(f"  Final Displacement Error:       {metrics['fde']:.3f} (normalized)")
    print(f"\n  Per-timestep errors:")
    for i, err in enumerate(metrics['timestep_errors'], 1):
        print(f"    Step {i}: {err:.3f}")
    print(f"{'='*60}")


def visualize_predictions(X_test, y_test, predictions, save_path, n_samples=6):
    """Create visualization of predictions vs ground truth"""
    print(f"\nCreating visualizations...")

    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

    # Select random samples
    indices = np.random.choice(len(X_test), n_samples, replace=False)

    for idx, sample_idx in enumerate(indices):
        row = idx // 2
        col = idx % 2
        ax = fig.add_subplot(gs[row, col])

        # Input trajectory
        input_traj = X_test[sample_idx, :, :3]  # Position only

        # Predicted trajectory
        pred_traj = predictions[sample_idx, :, :3]

        # Ground truth
        true_traj = y_test[sample_idx, :, :3]

        # Plot 2D projection (X-Y plane)
        ax.plot(input_traj[:, 0], input_traj[:, 1], 'b-o',
                label='Input', linewidth=2, markersize=6)
        ax.plot(pred_traj[:, 0], pred_traj[:, 1], 'r--s',
                label='Predicted', linewidth=2, markersize=6)
        ax.plot(true_traj[:, 0], true_traj[:, 1], 'g-^',
                label='Ground Truth', linewidth=2, markersize=6)

        # Calculate error
        error = np.sqrt(np.sum((pred_traj - true_traj) ** 2, axis=1))
        avg_error = np.mean(error)

        ax.set_xlabel('X', fontsize=10)
        ax.set_ylabel('Y', fontsize=10)
        ax.set_title(f'Sample {sample_idx} (Avg Error: {avg_error:.3f})',
                    fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')

    plt.suptitle('Trajectory Prediction Results (X-Y Plane)',
                fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved visualization to {save_path}")


def plot_error_distribution(predictions, targets, save_path):
    """Plot error distribution"""
    print(f"\nPlotting error distribution...")

    # Calculate position errors
    position_pred = predictions[:, :, :3]
    position_true = targets[:, :, :3]
    errors = np.sqrt(np.sum((position_pred - position_true) ** 2, axis=2))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Error histogram
    ax = axes[0]
    ax.hist(errors.flatten(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2,
              label=f'Mean: {np.mean(errors):.3f}')
    ax.axvline(np.median(errors), color='green', linestyle='--', linewidth=2,
              label=f'Median: {np.median(errors):.3f}')
    ax.set_xlabel('Position Error (normalized)', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Error over prediction horizon
    ax = axes[1]
    timestep_errors = np.mean(errors, axis=0)
    timestep_std = np.std(errors, axis=0)
    timesteps = np.arange(1, len(timestep_errors) + 1)

    ax.plot(timesteps, timestep_errors, 'b-o', linewidth=2, markersize=8,
           label='Mean Error')
    ax.fill_between(timesteps,
                    timestep_errors - timestep_std,
                    timestep_errors + timestep_std,
                    alpha=0.3, color='blue', label='± 1 Std Dev')
    ax.set_xlabel('Prediction Step', fontsize=11)
    ax.set_ylabel('Position Error (normalized)', fontsize=11)
    ax.set_title('Error vs Prediction Horizon', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(timesteps)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"  Saved error distribution to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate trajectory prediction model')
    parser.add_argument('--model', type=str, default='../models/best_trajectory_model.pth',
                       help='Path to trained model')
    parser.add_argument('--data_dir', type=str, default='../data',
                       help='Directory containing test data')
    parser.add_argument('--output_dir', type=str, default='../models',
                       help='Directory to save evaluation results')

    args = parser.parse_args()

    # Load model
    model, config = load_model(args.model)

    # Load test data
    X_test, y_test = load_test_data(args.data_dir)

    # Make predictions
    print(f"\nMaking predictions on test set...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    X_test_tensor = torch.FloatTensor(X_test).to(device)

    with torch.no_grad():
        predictions = model(X_test_tensor).cpu().numpy()

    print(f"  Predictions shape: {predictions.shape}")

    # Compute metrics
    metrics = compute_metrics(predictions, y_test)
    print_metrics(metrics)

    # Create visualizations
    output_path = Path(args.output_dir)
    visualize_predictions(X_test, y_test, predictions,
                         output_path / 'evaluation_predictions.png')
    plot_error_distribution(predictions, y_test,
                          output_path / 'evaluation_errors.png')

    print(f"\nEvaluation complete!")
    print(f"   Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

