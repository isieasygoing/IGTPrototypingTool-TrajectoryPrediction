#!/usr/bin/env python3
"""
Trajectory Data Preprocessing Script

This script prepares surgical instrument tracking data for LSTM training.
It reads CSV files from src/test/resources/, creates sliding windows,
normalizes the data, and splits into train/val/test sets.

Usage:
    python prepare_trajectory_data.py --input_dir ../src/test/resources --output_dir ../data
"""

import pandas as pd
import numpy as np
import argparse
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


# --- Quaternion helpers (w, x, y, z) ---

def _quat_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def _quat_conj(q):
    # q = [w, x, y, z]
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def _quat_mul(a, b):
    # Hamilton product, both [w, x, y, z]
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw
    ], dtype=float)


def _quat_make_continuous(q_prev, q_curr):
    # Flip sign of q_curr if needed so dot(q_prev, q_curr) >= 0
    if float(np.dot(q_prev, q_curr)) < 0.0:
        return -q_curr
    return q_curr


def extract_features(df, rotation_mode="qrel"):
    """Extract delta features.

    Returns array of shape [T-1, 7] with:
      - [dx, dy, dz, dqx, dqy, dqz, dqw]

    rotation_mode:
      - "dq"   : component-wise delta quaternion q[t]-q[t-1] (legacy)
      - "qrel" : relative quaternion qRel = conj(qPrev) ⊗ qCurr (recommended)
    """
    # Try different column name variations
    possible_names = {
        'x': ['x', 'X', 'X_Tool0', 'pos_x', 'position_x'],
        'y': ['y', 'Y', 'Y_Tool0', 'pos_y', 'position_y'],
        'z': ['z', 'Z', 'Z_Tool0', 'pos_z', 'position_z'],
        'qx': ['qx', 'QX', 'QX_Tool0', 'rot_x', 'rotation_x', 'quat_x'],
        'qy': ['qy', 'QY', 'QY_Tool0', 'rot_y', 'rotation_y', 'quat_y'],
        'qz': ['qz', 'QZ', 'QZ_Tool0', 'rot_z', 'rotation_z', 'quat_z'],
        'qw': ['qw', 'QW', 'QR_Tool0', 'rot_w', 'rotation_w', 'quat_w', 'rot_r', 'qr', 'QR'],
    }

    feature_columns = []
    for feature, variations in possible_names.items():
        found = False
        for var in variations:
            if var in df.columns:
                feature_columns.append(var)
                found = True
                break
        if not found:
            raise ValueError(f"Could not find column for {feature}")

    # Extract features and clean data
    print(f"  Original rows: {len(df)}")
    features_df = df[feature_columns].copy()

    features_df = features_df.replace([np.inf, -np.inf], np.nan)
    features_df = features_df.dropna()
    print(f"  Valid rows after cleaning: {len(features_df)}")

    if len(features_df) == 0:
        raise ValueError("No valid data remaining after removing NaN/Inf values")

    raw = features_df.values.astype(float)

    # raw layout according to feature_columns order: [x,y,z,qx,qy,qz,qw]
    # Convert to convenient arrays
    pos = raw[:, 0:3]
    qxyz = raw[:, 3:6]
    qw = raw[:, 6:7]

    # Quick sanity check: quaternion norm and common ordering mistakes.
    # If your CSV is actually [qw,qx,qy,qz] but mapped into [qx,qy,qz,qw], norms often look wrong.
    # This check doesn't prove correctness, but it catches the common "w-first" mismatch early.
    q_xyzw_raw = np.concatenate([qxyz, qw], axis=1)
    q_norm = np.linalg.norm(q_xyzw_raw, axis=1)
    if np.any(~np.isfinite(q_norm)):
        raise ValueError("Quaternion contains NaN/Inf after parsing")

    # Print a short summary once per file
    norm_med = float(np.median(q_norm))
    norm_p05 = float(np.quantile(q_norm, 0.05))
    norm_p95 = float(np.quantile(q_norm, 0.95))
    if not (0.7 <= norm_med <= 1.3):
        print(f"Warning: quaternion norm looks off (median={norm_med:.3f}, p05={norm_p05:.3f}, p95={norm_p95:.3f}).")
        print("This often indicates column order mismatch (e.g. CSV stores qw,qx,qy,qz) or unnormalized quaternions.")
        print(f"Mapped columns: qx='{feature_columns[3]}', qy='{feature_columns[4]}', qz='{feature_columns[5]}', qw='{feature_columns[6]}'")

    # Reorder into [w, x, y, z]
    q_wxyz = np.concatenate([qw, qxyz], axis=1)

    # Normalize and enforce sign continuity on absolute quaternions
    q_wxyz_norm = np.zeros_like(q_wxyz)
    q_wxyz_norm[0] = _quat_normalize(q_wxyz[0])
    for i in range(1, len(q_wxyz)):
        qc = _quat_normalize(q_wxyz[i])
        qp = q_wxyz_norm[i - 1]
        q_wxyz_norm[i] = _quat_make_continuous(qp, qc)

    # Position deltas
    dp = pos[1:] - pos[:-1]

    if rotation_mode == "dq":
        # Legacy: component-wise delta on (x,y,z,w) in original qx,qy,qz,qw order
        # We currently store q_wxyz_norm, so convert back to qx,qy,qz,qw
        q_xyzw = np.concatenate([q_wxyz_norm[:, 1:4], q_wxyz_norm[:, 0:1]], axis=1)
        dq = q_xyzw[1:] - q_xyzw[:-1]
    elif rotation_mode == "qrel":
        # Relative quaternion qRel = conj(qPrev) ⊗ qCurr, expressed as x,y,z,w to match legacy main code layout
        qrel_wxyz = np.zeros((len(q_wxyz_norm) - 1, 4), dtype=float)
        for i in range(1, len(q_wxyz_norm)):
            qp = q_wxyz_norm[i - 1]
            qc = q_wxyz_norm[i]
            qrel = _quat_mul(_quat_conj(qp), qc)
            qrel = _quat_normalize(qrel)

            # IMPORTANT: qRel and -qRel represent the same rotation.
            # Enforce a consistent sign convention (w>=0) to prevent flip noise in training.
            if qrel[0] < 0.0:
                qrel = -qrel

            qrel_wxyz[i - 1] = qrel

        # Convert to (x,y,z,w)
        dq = np.concatenate([qrel_wxyz[:, 1:4], qrel_wxyz[:, 0:1]], axis=1)
    else:
        raise ValueError(f"Unknown rotation_mode='{rotation_mode}', expected 'dq' or 'qrel'.")

    deltas = np.concatenate([dp, dq], axis=1)

    print(f"  Extracted features: {feature_columns}")
    print(f"  Feature shape: {raw.shape}")
    print(f"  Delta shape: {deltas.shape}")
    print(f"  rotation_mode: {rotation_mode}")

    return deltas


class TrajectoryDataPreprocessor:
    def __init__(self, sequence_length=10, prediction_steps=5, rotation_mode="qrel"):
        """
        Args:
            sequence_length: Number of past timesteps to use (input)
            prediction_steps: Number of future timesteps to predict (output)
            rotation_mode: "dq" (legacy) or "qrel" (recommended)
        """
        self.sequence_length = sequence_length
        self.prediction_steps = prediction_steps
        self.rotation_mode = rotation_mode
        self.scaler = StandardScaler()

    def load_csv(self, filepath, separator=';'):
        """Load tracking data from CSV file"""
        print(f"Loading {filepath}...")
        try:
            # Read file content
            with open(filepath, 'r') as f:
                lines = f.readlines()

            if not lines:
                return None

            # Remove trailing separator and whitespace from each line
            cleaned_lines = []
            for line in lines:
                line = line.strip()
                if line.endswith(separator):
                    line = line[:-1]
                if line:
                    cleaned_lines.append(line)

            from io import StringIO
            data_str = '\n'.join(cleaned_lines)

            df = pd.read_csv(StringIO(data_str), sep=separator)
            print(f"  Columns: {df.columns.tolist()}")
            print(f"  Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"  Error loading {filepath}: {e}")
            return None

    def create_sequences(self, data):
        """Create sliding window sequences"""
        X, y = [], []

        n_sequences = len(data) - self.sequence_length - self.prediction_steps
        if n_sequences <= 0:
            print(f"  Warning: Not enough data points. Need at least {self.sequence_length + self.prediction_steps}")
            return np.array([]), np.array([])

        for i in range(n_sequences):
            # Input: last sequence_length timesteps
            seq_in = data[i:i + self.sequence_length]
            # Output: next prediction_steps timesteps
            seq_out = data[i + self.sequence_length:i + self.sequence_length + self.prediction_steps]

            X.append(seq_in)
            y.append(seq_out)

        print(f"  Created {len(X)} sequences")
        return np.array(X), np.array(y)

    def normalize(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Normalize data using StandardScaler"""
        print("Normalizing data...")

        # Reshape for scaling
        n_train = X_train.shape[0]
        n_val = X_val.shape[0]
        n_test = X_test.shape[0]

        X_train_flat = X_train.reshape(-1, X_train.shape[-1])
        X_val_flat = X_val.reshape(-1, X_val.shape[-1])
        X_test_flat = X_test.reshape(-1, X_test.shape[-1])

        # Fit scaler on training data only
        X_train_norm = self.scaler.fit_transform(X_train_flat)
        X_val_norm = self.scaler.transform(X_val_flat)
        X_test_norm = self.scaler.transform(X_test_flat)

        # Reshape back
        X_train_norm = X_train_norm.reshape(X_train.shape)
        X_val_norm = X_val_norm.reshape(X_val.shape)
        X_test_norm = X_test_norm.reshape(X_test.shape)

        # Normalize outputs with same scaler
        y_train_flat = y_train.reshape(-1, y_train.shape[-1])
        y_val_flat = y_val.reshape(-1, y_val.shape[-1])
        y_test_flat = y_test.reshape(-1, y_test.shape[-1])

        y_train_norm = self.scaler.transform(y_train_flat).reshape(y_train.shape)
        y_val_norm = self.scaler.transform(y_val_flat).reshape(y_val.shape)
        y_test_norm = self.scaler.transform(y_test_flat).reshape(y_test.shape)

        print(f"  Scaler mean: {self.scaler.mean_}")
        print(f"  Scaler std: {self.scaler.scale_}")

        return (X_train_norm, X_val_norm, X_test_norm,
                y_train_norm, y_val_norm, y_test_norm)

    def save_scaler_params(self, filepath):
        """Save normalization parameters for Java"""
        # Keep feature names stable for Java consumption; semantics depend on rotation_mode.
        # If rotation_mode="qrel", dqx/dqy/dqz/dqw correspond to qRel(x,y,z,w).
        params = {
            'mean': self.scaler.mean_.tolist(),
            'std': self.scaler.scale_.tolist(),
            'features': ['dx', 'dy', 'dz', 'dqx', 'dqy', 'dqz', 'dqw'],
            'is_delta': True,
            'rotation_mode': self.rotation_mode
        }
        with open(filepath, 'w') as f:
            json.dump(params, f, indent=2)
        print(f"  Saved scaler parameters to {filepath}")

    def visualize_sample(self, X, y, idx=0, save_path=None):
        """Visualize a sample trajectory"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Position (x, y, z)
        ax = axes[0, 0]
        ax.plot(X[idx, :, 0], label='x (input)', marker='o')
        ax.plot(range(self.sequence_length, self.sequence_length + self.prediction_steps),
                y[idx, :, 0], label='x (predicted)', marker='s', linestyle='--')
        ax.set_title('X Position')
        ax.legend()
        ax.grid(True)

        ax = axes[0, 1]
        ax.plot(X[idx, :, 1], label='y (input)', marker='o')
        ax.plot(range(self.sequence_length, self.sequence_length + self.prediction_steps),
                y[idx, :, 1], label='y (predicted)', marker='s', linestyle='--')
        ax.set_title('Y Position')
        ax.legend()
        ax.grid(True)

        ax = axes[1, 0]
        ax.plot(X[idx, :, 2], label='z (input)', marker='o')
        ax.plot(range(self.sequence_length, self.sequence_length + self.prediction_steps),
                y[idx, :, 2], label='z (predicted)', marker='s', linestyle='--')
        ax.set_title('Z Position')
        ax.legend()
        ax.grid(True)

        # 3D trajectory
        ax = axes[1, 1]
        ax.plot(X[idx, :, 0], X[idx, :, 1], label='Input', marker='o')
        ax.plot(y[idx, :, 0], y[idx, :, 1], label='Output', marker='s', linestyle='--')
        ax.set_title('2D Trajectory (X-Y)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.legend()
        ax.grid(True)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            print(f"  Saved visualization to {save_path}")
        else:
            plt.show()

def main():
    parser = argparse.ArgumentParser(description='Preprocess trajectory data for LSTM training')
    parser.add_argument('--input_dir', type=str, default='../src/test/resources',
                      help='Directory containing CSV files')
    parser.add_argument('--output_dir', type=str, default='../data',
                      help='Output directory for preprocessed data')
    parser.add_argument('--sequence_length', type=int, default=10,
                      help='Number of input timesteps')
    parser.add_argument('--prediction_steps', type=int, default=5,
                      help='Number of output timesteps')
    parser.add_argument('--test_size', type=float, default=0.15,
                      help='Test set size')
    parser.add_argument('--val_size', type=float, default=0.15,
                      help='Validation set size')
    parser.add_argument('--rotation_mode', type=str, default='qrel', choices=['dq', 'qrel'],
                      help='Quaternion feature engineering: dq (legacy q[t]-q[t-1]) or qrel (conj(qPrev)⊗qCurr)')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    preprocessor = TrajectoryDataPreprocessor(
        sequence_length=args.sequence_length,
        prediction_steps=args.prediction_steps,
        rotation_mode=args.rotation_mode
    )

    # Find all CSV files
    input_path = Path(args.input_dir)
    csv_files = list(input_path.glob('*.csv'))
    print(f"\\nFound {len(csv_files)} CSV files")

    # Load and process all CSV files
    all_X = []
    all_y = []

    for csv_file in csv_files:
        print(f"\\nProcessing {csv_file.name}...")
        df = preprocessor.load_csv(csv_file)

        if df is None or len(df) == 0:
            continue

        try:
            features = extract_features(df, rotation_mode=preprocessor.rotation_mode)
            X, y = preprocessor.create_sequences(features)

            if len(X) > 0:
                all_X.append(X)
                all_y.append(y)
        except Exception as e:
            print(f"  Error processing {csv_file.name}: {e}")
            continue

    if not all_X:
        print("\\nNo data could be processed!")
        return

    # Concatenate all data
    X_all = np.vstack(all_X)
    y_all = np.vstack(all_y)

    print(f"\\nTotal data:")
    print(f"   Sequences: {X_all.shape[0]}")
    print(f"   Input shape: {X_all.shape}")
    print(f"   Output shape: {y_all.shape}")

    # Train/Val/Test split (70/15/15)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_all, y_all, test_size=(args.test_size + args.val_size), random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=args.test_size/(args.test_size + args.val_size), random_state=42
    )

    print(f"\\nSplit:")
    print(f"   Training: {X_train.shape[0]} sequences ({X_train.shape[0]/X_all.shape[0]*100:.1f}%)")
    print(f"   Validation: {X_val.shape[0]} sequences ({X_val.shape[0]/X_all.shape[0]*100:.1f}%)")
    print(f"   Test: {X_test.shape[0]} sequences ({X_test.shape[0]/X_all.shape[0]*100:.1f}%)")

    # Normalize
    X_train_norm, X_val_norm, X_test_norm, y_train_norm, y_val_norm, y_test_norm = \
        preprocessor.normalize(X_train, X_val, X_test, y_train, y_val, y_test)

    # Save
    output_path = Path(args.output_dir)
    np.save(output_path / 'X_train.npy', X_train_norm)
    np.save(output_path / 'X_val.npy', X_val_norm)
    np.save(output_path / 'X_test.npy', X_test_norm)
    np.save(output_path / 'y_train.npy', y_train_norm)
    np.save(output_path / 'y_val.npy', y_val_norm)
    np.save(output_path / 'y_test.npy', y_test_norm)

    # Save scaler for Java
    if os.path.exists('src/main/resources/model'):
        scaler_path = 'src/main/resources/model/scaler_params.json'
    else:
        scaler_path = '../src/main/resources/model/scaler_params.json'

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    preprocessor.save_scaler_params(scaler_path)

    # Visualize sample
    preprocessor.visualize_sample(X_train, y_train, idx=0,
                                  save_path=output_path / 'sample_trajectory.png')

    print(f"\\nData preprocessing complete!")
    print(f"   Output directory: {args.output_dir}")
    print(f"\\nNext step: Train the model with:")
    print(f"   python train_trajectory_lstm.py")

if __name__ == "__main__":
    main()

