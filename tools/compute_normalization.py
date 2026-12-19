#!/usr/bin/env python3
"""
Compute normalization statistics (mean and std) for latent features.

Usage:
    python tools/compute_normalization.py --data_roots /path/to/data1 /path/to/data2 \
                                          --latent_model model_name \
                                          --output normalization.json \
                                          --max_files 10000

    python tools/compute_normalization.py --data_roots /path/to/Objaverse \
                                          --latent_dir_name shape_latents \
                                          --latent_model model_name \
                                          --recursive \
                                          --output normalization.json
"""

import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np
import torch


def find_latent_files(data_roots, latent_dir_name, latent_model, recursive=False):
    """Find all .npz files for a given latent model."""
    files = []
    for root in data_roots:
        root = Path(root)
        latent_dirs = root.glob(f"**/{latent_dir_name}/{latent_model}") if recursive else [root / latent_dir_name / latent_model]
        for latent_dir in latent_dirs:
            if latent_dir.exists():
                npz_files = sorted(latent_dir.glob("*.npz"))
                files.extend(npz_files)
                print(f"Found {len(npz_files)} files in {latent_dir}")
    return files


def compute_statistics_welford(files, max_files=None):
    """
    Compute mean and std using Welford's online algorithm.
    This is numerically stable and memory efficient.
    """
    if max_files is not None and len(files) > max_files:
        print(f"Sampling {max_files} files from {len(files)} total files")
        files = np.random.choice(files, max_files, replace=False)

    n = 0  # Total number of samples
    mean = None
    M2 = None  # Sum of squared differences from current mean

    print(f"Computing statistics from {len(files)} files...")
    for file_path in tqdm(files):
        try:
            data = np.load(file_path)
            feats = data['feats']  # Shape: (num_voxels, num_channels)

            if mean is None:
                num_channels = feats.shape[1]
                mean = np.zeros(num_channels, dtype=np.float64)
                M2 = np.zeros(num_channels, dtype=np.float64)

            # Welford's online algorithm
            for feat in feats:
                n += 1
                delta = feat - mean
                mean += delta / n
                delta2 = feat - mean
                M2 += delta * delta2

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue

    if n == 0:
        raise ValueError("No valid samples found!")

    # Compute variance and std
    variance = M2 / n
    std = np.sqrt(variance)

    print(f"\nProcessed {n} total voxels from {len(files)} files")
    print(f"Feature dimensionality: {len(mean)}")

    return mean, std


def compute_statistics_batch(files, max_files=None, batch_size=1000):
    """
    Alternative method: load features in batches and compute statistics.
    Uses more memory but can be faster for large datasets.
    """
    if max_files is not None and len(files) > max_files:
        print(f"Sampling {max_files} files from {len(files)} total files")
        files = np.random.choice(files, max_files, replace=False)

    all_feats = []

    print(f"Loading features from {len(files)} files...")
    for file_path in tqdm(files):
        try:
            data = np.load(file_path)
            feats = data['feats']
            all_feats.append(feats)

            # Process in batches to avoid memory issues
            if len(all_feats) >= batch_size:
                all_feats = [np.concatenate(all_feats, axis=0)]

        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue

    if not all_feats:
        raise ValueError("No valid samples found!")

    # Concatenate all features
    all_feats = np.concatenate(all_feats, axis=0)
    print(f"\nTotal voxels: {all_feats.shape[0]}")
    print(f"Feature dimensionality: {all_feats.shape[1]}")

    # Compute statistics
    mean = np.mean(all_feats, axis=0)
    std = np.std(all_feats, axis=0)

    return mean, std


def main():
    parser = argparse.ArgumentParser(description="Compute normalization statistics for latent features")
    parser.add_argument("--data_roots", nargs="+", required=True,
                        help="Root directories containing latent directories")
    parser.add_argument("--latent_dir_name", type=str, default="shape_latents",
                        help="Name of the latent parent directory, e.g. latents or shape_latents")
    parser.add_argument("--latent_model", type=str, default="octbvh_0530_channel32_bbox6_normal4_area1_edge1_00136.model",
                        help="Name of the latent model directory")
    parser.add_argument("--recursive", action="store_true",
                        help="Recursively search data_roots for <latent_dir_name>/<latent_model>")
    parser.add_argument("--output", type=str, default="normalization.json",
                        help="Output JSON file path")
    parser.add_argument("--max_files", type=int, default=None,
                        help="Maximum number of files to process (None = all files)")
    parser.add_argument("--method", choices=["welford", "batch"], default="welford",
                        help="Computation method: 'welford' (memory efficient) or 'batch' (faster but uses more memory)")
    parser.add_argument("--batch_size", type=int, default=1000,
                        help="Batch size for batch method")

    args = parser.parse_args()

    # Find all latent files
    files = find_latent_files(args.data_roots, args.latent_dir_name, args.latent_model, args.recursive)

    if not files:
        print("No latent files found!")
        return

    print(f"Total files found: {len(files)}")

    # Compute statistics
    if args.method == "welford":
        mean, std = compute_statistics_welford(files, args.max_files)
    else:
        mean, std = compute_statistics_batch(files, args.max_files, args.batch_size)

    # Convert to list for JSON serialization
    result = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "num_files": len(files) if args.max_files is None else min(len(files), args.max_files),
        "latent_dir_name": args.latent_dir_name,
        "latent_model": args.latent_model,
        "data_roots": args.data_roots,
        "recursive": args.recursive,
    }

    # Print results
    print("\n" + "=" * 80)
    print("Normalization Statistics:")
    print("=" * 80)
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    print("=" * 80)

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(result, f, indent=4)

    print(f"\nSaved normalization statistics to: {output_path}")
    print("\nYou can copy the 'mean' and 'std' arrays into your config file.")


if __name__ == "__main__":
    main()
