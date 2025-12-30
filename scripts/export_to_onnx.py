#!/usr/bin/env python3
"""
Export PyTorch LSTM Model to ONNX Format

This script exports the trained PyTorch model to ONNX format for use in Java.

Usage:
    python export_to_onnx.py --model ../models/best_trajectory_model.pth --output ../src/main/resources/model/trajectory_model.onnx
"""

import torch
import torch.nn as nn
import argparse
import os
from pathlib import Path
import numpy as np


class TrajectoryLSTM(nn.Module):
    """LSTM model for trajectory prediction (must match training model)"""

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
    """Load trained PyTorch model"""
    print(f"\nLoading model from {model_path}...")

    checkpoint = torch.load(model_path, map_location='mps')
    config = checkpoint['config']

    print(f"  Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"  Validation loss: {checkpoint['val_loss']:.6f}")
    print(f"  Model config:")
    for key, value in config.items():
        print(f"    {key}: {value}")

    # Create model
    model = TrajectoryLSTM(
        input_size=config['input_size'],
        hidden_size_1=config['hidden_size_1'],
        hidden_size_2=config['hidden_size_2'],
        prediction_steps=config['prediction_steps'],
        dropout=config['dropout']
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, config


def export_to_onnx(model, output_path, sequence_length=10, input_size=7):
    """Export model to ONNX format"""
    print(f"\nExporting to ONNX...")

    # Create dummy input
    dummy_input = torch.randn(1, sequence_length, input_size)

    # Export using legacy exporter (more stable for Python 3.14)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        dynamo=False  # Use legacy exporter
    )

    print(f"Exported to {output_path}")

    # Get file size
    file_size = os.path.getsize(output_path)
    print(f"  File size: {file_size / 1024:.1f} KB")


def verify_onnx_model(onnx_path, model, sequence_length=10, input_size=7):
    """Verify ONNX model produces same output as PyTorch"""
    print(f"\nVerifying ONNX model...")

    try:
        import onnx
        import onnxruntime as ort
    except ImportError:
        print("Warning: onnx or onnxruntime not installed. Skipping verification.")
        print("Install with: pip install onnx onnxruntime")
        return

    # Load ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model is valid")

    # Test inference
    ort_session = ort.InferenceSession(onnx_path)

    # Create test input
    test_input = torch.randn(1, sequence_length, input_size)

    # PyTorch inference
    with torch.no_grad():
        pytorch_output = model(test_input).numpy()

    # ONNX inference
    ort_inputs = {ort_session.get_inputs()[0].name: test_input.numpy()}
    onnx_output = ort_session.run(None, ort_inputs)[0]

    # Compare outputs
    diff = np.abs(pytorch_output - onnx_output).max()
    print(f"  Max difference: {diff:.8f}")

    if diff < 1e-5:
        print("ONNX model matches PyTorch (diff < 1e-5)")
    else:
        print(f"Warning: ONNX output differs from PyTorch by {diff}")

    # Test inference time
    import time
    n_runs = 100
    start = time.time()
    for _ in range(n_runs):
        _ = ort_session.run(None, ort_inputs)
    elapsed = (time.time() - start) / n_runs * 1000

    print(f"  Average inference time: {elapsed:.2f} ms")

    if elapsed < 50:
        print("Inference time meets real-time requirement (< 50ms)")
    else:
        print(f"Warning: Inference time ({elapsed:.2f}ms) may be too slow")


def test_java_compatibility(onnx_path):
    """Print information for Java integration"""
    print(f"\n☕ Java Integration Info:")
    print(f"  ONNX model path: {onnx_path}")
    print(f"  Add to your Java project:")
    print(f"    1. Place model at: src/main/resources/model/trajectory_model.onnx")
    print(f"    2. Use ONNX Runtime Java API to load model")
    print(f"    3. Input shape: [1, sequence_length, 7]")
    print(f"    4. Output shape: [1, prediction_steps, 7]")
    print(f"    5. Features: [x, y, z, qx, qy, qz, qw]")
    print(f"    6. Remember to normalize inputs using scaler_params.json")


def main():
    parser = argparse.ArgumentParser(description='Export PyTorch model to ONNX')
    parser.add_argument('--model', type=str, default='../models/best_trajectory_model.pth',
                       help='Path to trained PyTorch model')
    parser.add_argument('--output', type=str,
                       default='../src/main/resources/model/trajectory_model.onnx',
                       help='Output path for ONNX model')
    parser.add_argument('--verify', action='store_true', default=True,
                       help='Verify ONNX model after export')

    args = parser.parse_args()

    # Load model
    model, config = load_model(args.model)

    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Export to ONNX
    export_to_onnx(
        model,
        args.output,
        sequence_length=config['sequence_length'],
        input_size=config['input_size']
    )

    # Verify
    if args.verify:
        verify_onnx_model(
            args.output,
            model,
            sequence_length=config['sequence_length'],
            input_size=config['input_size']
        )

    # Java compatibility info
    test_java_compatibility(args.output)

    print(f"\nExport complete!")
    print(f"\nYour model is ready to use in the Java application!")
    print(f"   Run: ./gradlew run")


if __name__ == "__main__":
    main()

