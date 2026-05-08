#!/usr/bin/env python3
"""
VLM Performance Analysis for Different Image Sizes
Analyzes speed, memory, and accuracy performance of VLMs with resized images.
"""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import statistics
import math
import random
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Configuration constants - easily modifiable
MAX_MEGAPIXELS = 10.0  # Maximum megapixels to analyze
EXAMPLES_PER_BUCKET = 3  # Number of illustrative examples per bucket

# Define megapixel buckets - easily configurable
DEFAULT_BUCKETS = [
    (0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, MAX_MEGAPIXELS)
]

def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL file."""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def get_mpx_bucket(mpx: float, buckets: List[Tuple[float, float]]) -> str:
    """Get the bucket label for a given megapixel value."""
    for i, (low, high) in enumerate(buckets):
        if low <= mpx < high:
            if high == float('inf'):
                return f"[{low:.2f}MP, +inf)"
            return f"[{low:.2f}MP, {high:.2f}MP)"
    return "Unknown"

def calculate_metrics(items: List[Dict]) -> Dict:
    """Calculate aggregate metrics for a list of items."""
    if not items:
        return {
            'count': 0,
            'accuracy': 0.0,
            'avg_latency': 0.0,
            'avg_tokens_per_s': 0.0,
            'avg_gpu_mem': 0.0,
            'avg_cpu_mem': 0.0,
            'avg_dist_error': 0.0,
            'avg_text_tokens': 0.0
        }
    
    accuracies = [1 if item.get('pred_result', False) else 0 for item in items]
    latencies = [item.get('latency_s', 0) for item in items]
    tokens_per_s = [item.get('tokens_per_s', 0) for item in items]
    gpu_mem = [item.get('gpu_mem_MB', 0) for item in items]
    cpu_mem = [item.get('cpu_mem_MB', 0) for item in items]
    dist_errors = [item.get('dist_to_gt_center_pixels', 0) for item in items]
    text_tokens = [item.get('text_input_tokens', 0) for item in items]
    
    return {
        'count': len(items),
        'accuracy': sum(accuracies) / len(accuracies) if accuracies else 0,
        'avg_latency': sum(latencies) / len(latencies) if latencies else 0,
        'avg_tokens_per_s': sum(tokens_per_s) / len(tokens_per_s) if tokens_per_s else 0,
        'avg_gpu_mem': sum(gpu_mem) / len(gpu_mem) if gpu_mem else 0,
        'avg_cpu_mem': sum(cpu_mem) / len(cpu_mem) if cpu_mem else 0,
        'avg_dist_error': sum(dist_errors) / len(dist_errors) if dist_errors else 0,
        'avg_text_tokens': sum(text_tokens) / len(text_tokens) if text_tokens else 0
    }

def analyze_by_buckets(data: List[Dict], buckets: List[Tuple[float, float]], 
                      mode: str = 'all') -> str:
    """Analyze performance by megapixel buckets."""
    filtered_data = []
    for item in data:
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        if mpx <= MAX_MEGAPIXELS:
            filtered_data.append(item)

    bucket_data = defaultdict(list)
    
    for item in filtered_data:
        if mode == 'resize_only' and not item.get('was_resized', True):
            continue
        if mode == 'no_resize' and item.get('was_resized', False):
            continue
        
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        bucket = get_mpx_bucket(mpx, buckets)
        bucket_data[bucket].append(item)
    
    # Create output
    if mode == 'all':
        title = "PERFORMANCE BY PIXEL BUCKET"
    elif mode == 'resize_only':
        title = "RESIZE-ONLY PERFORMANCE BY PIXEL BUCKET"
    elif mode == 'no_resize':
        title = "NO-RESIZE PERFORMANCE BY PIXEL BUCKET"
    output = [f"\n{title}"]
    output.append("=" * 90)
    output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Accuracy':>10} {'Latency(s)':>12} {'Tokens/s':>10} {'GPU(MB)':>10}")
    output.append("-" * 90)
    
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        metrics = calculate_metrics(bucket_data.get(bucket_label, []))
        
        output.append(f"{bucket_label:<20} {metrics['count']:>8} "
                     f"{metrics['accuracy']:>10.3f} {metrics['avg_latency']:>12.3f} "
                     f"{metrics['avg_tokens_per_s']:>10.1f} {metrics['avg_gpu_mem']:>10.1f}")
    
    return "\n".join(output)

def analyze_resize_impact(data: List[Dict]) -> str:
    """Analyze accuracy changes when resizing images."""
    resize_groups = defaultdict(list)
    original_bucket_metrics = {}
    bucket_data = defaultdict(list)
    
    for item in data:
        orig_mpx = item.get('original_mpx_bucket', 0)
        if orig_mpx > 0:
            bucket_data[orig_mpx].append(item)
    
    # Calculate baseline accuracy for each original bucket
    for orig_mpx, items in bucket_data.items():
        if items:
            accuracies = [1 if item.get('pred_result', False) else 0 for item in items]
            latencies = [item.get('latency_s', 0) for item in items]
            tokens_per_s = [item.get('tokens_per_s', 0) for item in items]
            
            original_bucket_metrics[orig_mpx] = {
                'accuracy': sum(accuracies) / len(accuracies),
                'latency': sum(latencies) / len(latencies) if latencies else 0,
                'tokens_per_s': sum(tokens_per_s) / len(tokens_per_s) if tokens_per_s else 0
            }
    
    # Group resize operations
    for item in data:
        if item.get('was_resized', False):
            orig = item.get('original_mpx_bucket', 0)
            resized = item.get('resized_mpx_bucket', 0)
            if orig and resized and orig != resized:
                key = f"{orig:.0f}MP→{resized:.0f}MP"
                resize_groups[key].append(item)

    # Split into upscaling and downscaling groups
    upscaling_groups = {}
    downscaling_groups = {}
    
    for key, items in resize_groups.items():
        orig_mpx = float(key.split('→')[0].replace('MP',''))
        resized_mpx = float(key.split('→')[1].replace('MP',''))
        
        if resized_mpx > orig_mpx:
            upscaling_groups[key] = items
        else:
            downscaling_groups[key] = items

    output = ["\nRESIZE IMPACT ANALYSIS"]
    output.append("=" * 90)

    def add_resize_table(groups, title):
        if not groups:
            return
            
        output.append(f"\n{title}")
        output.append("-" * 90)
        output.append(f"{'Resize Direction':<20} {'Count':>8} {'Δ Accuracy':>12} {'Δ Latency(s)':>14} {'Δ Tokens/s':>12}")
        output.append("-" * 90)
        
        for key in sorted(groups.keys(), 
                         key=lambda x: (float(x.split('→')[0].replace('MP','')), 
                                       float(x.split('→')[1].replace('MP','')))):
            items = groups[key]
            orig_mpx = float(key.split('→')[0].replace('MP',''))
            
            # Calculate current metrics after resize
            accuracies = [1 if item.get('pred_result', False) else 0 for item in items]
            latencies = [item.get('latency_s', 0) for item in items]
            tokens_per_s = [item.get('tokens_per_s', 0) for item in items]
            
            current_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0
            current_latency = sum(latencies) / len(latencies) if latencies else 0
            current_tokens_per_s = sum(tokens_per_s) / len(tokens_per_s) if tokens_per_s else 0
            
            # Calculate deltas from original bucket baseline
            baseline_metrics = original_bucket_metrics.get(orig_mpx, {'accuracy': 0, 'latency': 0, 'tokens_per_s': 0})
            
            delta_accuracy = current_accuracy - baseline_metrics['accuracy']
            delta_latency = current_latency - baseline_metrics['latency']
            delta_tokens_per_s = current_tokens_per_s - baseline_metrics['tokens_per_s']
            
            output.append(f"{key:<20} {len(items):>8} "
                         f"{delta_accuracy:>+12.3f} {delta_latency:>+14.3f} {delta_tokens_per_s:>+12.1f}")

    # Add upscaling table
    add_resize_table(upscaling_groups, "UPSCALING (Lower → Higher Resolution)")
    
    # Add downscaling table  
    add_resize_table(downscaling_groups, "DOWNSCALING (Higher → Lower Resolution)")
    
    # Add summary if both exist
    if upscaling_groups and downscaling_groups:
        output.append("\nSUMMARY:")
        output.append(f"Upscaling operations: {len(upscaling_groups)} resize patterns")
        output.append(f"Downscaling operations: {len(downscaling_groups)} resize patterns")

    return "\n".join(output)

def select_illustrative_examples(data: List[Dict], buckets: List[Tuple[float, float]]) -> str:
    """Select illustrative examples from each bucket for manual verification."""
    bucket_data = defaultdict(list)
    
    for item in data:
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        bucket = get_mpx_bucket(mpx, buckets)
        bucket_data[bucket].append(item)
    
    output = ["\nILLUSTRATIVE EXAMPLES FOR MANUAL VERIFICATION"]
    output.append("=" * 90)
    
    total_examples = 0
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        items = bucket_data.get(bucket_label, [])
        
        if not items:
            continue
            
        output.append(f"\nBucket: {bucket_label}")
        output.append("-" * 60)
        
        # Select diverse examples: high accuracy, low accuracy, and median
        sorted_by_accuracy = sorted(items, key=lambda x: (x.get('pred_result', False), -x.get('dist_to_gt_center_pixels', float('inf'))))
        
        examples_to_show = min(EXAMPLES_PER_BUCKET, len(items))
        if examples_to_show >= 3:
            # Select high, medium, low performing examples
            indices = [0, len(sorted_by_accuracy)//2, len(sorted_by_accuracy)-1]
            selected = [sorted_by_accuracy[i] for i in indices[:examples_to_show]]
        else:
            # Just take the first N examples
            selected = sorted_by_accuracy[:examples_to_show]
        
        for i, example in enumerate(selected, 1):
            accuracy_status = "✓ CORRECT" if example.get('pred_result', False) else "✗ INCORRECT"
            orig_mpx = example.get('original_mpx_bucket', 'N/A')
            resized_mpx = example.get('resized_mpx_bucket', 'N/A')
            was_resized = "YES" if example.get('was_resized', False) else "NO"
            error_px = example.get('dist_to_gt_center_pixels', 0)
            
            # Try to get image identifier
            image_id = example.get('image_id') or example.get('image_path')
            
            output.append(f"  Example {i}: {image_id}")
            output.append(f"    Result: {accuracy_status}")
            output.append(f"    Original: {orig_mpx}MP → Resized: {resized_mpx}MP (Resized: {was_resized})")
            output.append(f"    Error: {error_px:.1f} pixels")
            output.append(f"    Latency: {example.get('latency_s', 0):.3f}s")
            output.append("")
            
        total_examples += len(selected)
    
    output.append(f"Total examples selected: {total_examples}")
    output.append("=" * 90)
    
    return "\n".join(output)

def analyze_pixel_error(data: List[Dict], buckets: List[Tuple[float, float]]) -> str:
    """Analyze localization error by image size."""
    bucket_data = defaultdict(list)
    
    for item in data:
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        bucket = get_mpx_bucket(mpx, buckets)
        bucket_data[bucket].append(item)
    
    output = ["\nLOCALIZATION ERROR ANALYSIS"]
    output.append("=" * 90)
    # Table 1: Absolute pixel error - All predictions
    output.append("\nABSOLUTE PIXEL ERROR - ALL PREDICTIONS")
    output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Avg Error(px)':>15} {'Median Error':>15} {'Std Dev':>12}")
    output.append("-" * 90)

    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        items = bucket_data.get(bucket_label, [])
        
        if items:
            errors = [item.get('dist_to_gt_center_pixels', 0) for item in items]
            avg_error = sum(errors) / len(errors)
            median_error = statistics.median(errors) if errors else 0
            std_dev = statistics.stdev(errors) if len(errors) > 1 else 0
            
            output.append(f"{bucket_label:<20} {len(items):>8} "
                         f"{avg_error:>15.1f} {median_error:>15.1f} {std_dev:>12.1f}")
    
    # Table 2: Absolute pixel error - Incorrect predictions only
    output.append("\nABSOLUTE PIXEL ERROR - INCORRECT PREDICTIONS ONLY")
    output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Avg Error(px)':>15} {'Median Error':>15} {'Std Dev':>12}")
    output.append("-" * 90)
    
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        items = [item for item in bucket_data.get(bucket_label, []) 
                if not item.get('pred_result', False)]
        
        if items:
            errors = [item.get('dist_to_gt_center_pixels', 0) for item in items]
            avg_error = sum(errors) / len(errors)
            median_error = statistics.median(errors) if errors else 0
            std_dev = statistics.stdev(errors) if len(errors) > 1 else 0
            
            output.append(f"{bucket_label:<20} {len(items):>8} "
                         f"{avg_error:>15.1f} {median_error:>15.1f} {std_dev:>12.1f}")
    
    # Table 3: Normalized error ratios - All predictions
    output.append("\nNORMALIZED ERROR RATIO (ERROR/IMAGE_DIMENSION) - ALL PREDICTIONS")
    output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Avg Ratio %':>15} {'Median Ratio %':>15} {'Std Dev %':>12}")
    output.append("-" * 90)
    
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        items = bucket_data.get(bucket_label, [])
        
        if items:
            # Calculate normalized error (as percentage of image dimension)
            norm_errors = []
            for item in items:
                error_px = item.get('dist_to_gt_center_pixels', 0)
                image_size = item.get('resized_image_size', [0, 0])
                
                if len(image_size) >= 2 and image_size[0] > 0 and image_size[1] > 0:
                    width, height = image_size
                    diagonal = math.sqrt(width**2 + height**2)
                    norm_errors.append((error_px / diagonal) * 100)  # as percentage

            if norm_errors:
                avg_norm = sum(norm_errors) / len(norm_errors)
                median_norm = statistics.median(norm_errors)
                std_dev_norm = statistics.stdev(norm_errors) if len(norm_errors) > 1 else 0
                
                output.append(f"{bucket_label:<20} {len(norm_errors):>8} "
                             f"{avg_norm:>15.2f} {median_norm:>15.2f} {std_dev_norm:>12.2f}")
            else:
                output.append(f"{bucket_label:<20} {len(items):>8} {'N/A':>15} {'N/A':>15} {'N/A':>12}")
    
    # Table 4: Normalized error ratios - Incorrect predictions only
    output.append("\nNORMALIZED ERROR RATIO (%) - INCORRECT PREDICTIONS ONLY")
    output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Avg Ratio %':>15} {'Median Ratio %':>15} {'Std Dev %':>12}")
    output.append("-" * 90)
    
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        items = [item for item in bucket_data.get(bucket_label, []) 
                if not item.get('pred_result', False)]
        
        if items:
            norm_errors = []
            for item in items:
                error_px = item.get('dist_to_gt_center_pixels', 0)
                
                # Get image dimensions the same way as above
                image_size = item.get('resized_image_size' if item.get('was_resized', False) else 'original_image_size', [0, 0])
                
                if len(image_size) >= 2 and image_size[0] > 0 and image_size[1] > 0:
                    width, height = image_size
                    diagonal = math.sqrt(width**2 + height**2)
                    norm_errors.append((error_px / diagonal) * 100)  # as percentage
            
            # Output calculation results or N/A if no valid data
            if norm_errors:
                avg_norm = sum(norm_errors) / len(norm_errors)
                median_norm = statistics.median(norm_errors)
                std_dev_norm = statistics.stdev(norm_errors) if len(norm_errors) > 1 else 0
                
                output.append(f"{bucket_label:<20} {len(norm_errors):>8} "
                             f"{avg_norm:>15.2f} {median_norm:>15.2f} {std_dev_norm:>12.2f}")
            else:
                output.append(f"{bucket_label:<20} {len(items):>8} {'N/A':>15} {'N/A':>15} {'N/A':>12}")

    return "\n".join(output)

def analyze_scaling_laws(data: List[Dict]) -> str:
    """Analyze how latency and memory scale with image size."""
    mpx_groups = defaultdict(list)
    
    for item in data:
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        if mpx > 0:
            mpx_groups[mpx].append(item)
    
    output = ["\nSCALING LAWS ANALYSIS"]
    output.append("=" * 90)
    
    if len(mpx_groups) >= 3:
        # Calculate scaling exponents using log-log regression
        mpx_values = []
        latencies = []
        gpu_mems = []
        
        for mpx, items in sorted(mpx_groups.items()):
            metrics = calculate_metrics(items)
            if metrics['count'] > 0:
                mpx_values.append(mpx)
                latencies.append(metrics['avg_latency'])
                gpu_mems.append(metrics['avg_gpu_mem'])
        
        if len(mpx_values) >= 3:
            # Simple linear regression in log space
            def fit_power_law(x_vals, y_vals):
                if not all(x > 0 and y > 0 for x, y in zip(x_vals, y_vals)):
                    return None, None
                
                log_x = [math.log(x) for x in x_vals]
                log_y = [math.log(y) for y in y_vals]
                n = len(log_x)
                
                sum_x = sum(log_x)
                sum_y = sum(log_y)
                sum_xy = sum(x*y for x, y in zip(log_x, log_y))
                sum_x2 = sum(x*x for x in log_x)
                
                slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
                intercept = (sum_y - slope * sum_x) / n
                
                return slope, math.exp(intercept)
            
            latency_exp, latency_coef = fit_power_law(mpx_values, latencies)
            mem_exp, mem_coef = fit_power_law(mpx_values, gpu_mems)
            
            if latency_exp is not None:
                output.append(f"Latency scaling: {latency_coef:.3f} × (megapixels)^{latency_exp:.2f}")
            if mem_exp is not None:
                output.append(f"Memory scaling:  {mem_coef:.1f} × (megapixels)^{mem_exp:.2f}")
            
            output.append("")
            output.append("Interpretation:")
            if latency_exp is not None:
                if latency_exp < 1:
                    output.append(f"- Latency shows sublinear scaling (exponent={latency_exp:.2f})")
                elif latency_exp > 1:
                    output.append(f"- Latency shows superlinear scaling (exponent={latency_exp:.2f})")
                else:
                    output.append(f"- Latency shows linear scaling (exponent={latency_exp:.2f})")
    
    return "\n".join(output)

def visualize_predictions(data: List[Dict], image_path: str, resize_image_path: str, output_dir: Path, seed: int = None, target_image: str = None) -> str:
    """Visualize ground truth and predictions for the first image with multiple resizes."""
    # Find the first image with multiple resizes
    image_groups = defaultdict(list)
    for item in data:
        image_id = item.get('image_id') or item.get('original_image_id') or item.get('filename')
        if image_id:
            image_groups[image_id].append(item)
    
    # Filter groups to only those with multiple resizes
    multi_resize_groups = {img_id: items for img_id, items in image_groups.items() if len(items) > 1}
    
    if not multi_resize_groups:
        return "No images with multiple resizes found for visualization"

    if seed is not None:
        # Set random seed for reproducibility
        random.seed(seed)
        
        # Randomly select an image from the groups with multiple resizes
        image_ids = list(multi_resize_groups.keys())
        target_image = random.choice(image_ids)
        target_items = sorted(multi_resize_groups[target_image], key=lambda x: x.get('resized_mpx_bucket', 0))
        output_prefix = f"RANDOMLY SELECTED (seed={seed})"
    else:
        # Use the first image with multiple resizes (original behavior)
        target_image = next(iter(multi_resize_groups.keys()))
        target_items = sorted(multi_resize_groups[target_image], key=lambda x: x.get('resized_mpx_bucket', 0))
        output_prefix = "FIRST AVAILABLE"
    
    if not target_image or not target_items:
        return "No suitable image found for visualization"
    
    # Extract just the filename from image_id
    filename = os.path.basename(target_image)
    
    output = [f"\n{output_prefix} VISUALIZATION OF PREDICTIONS: {target_image}"]
    output.append("=" * 90)
    
    visualized_images = []
    
    for i, item in enumerate(target_items):
        was_resized = item.get('was_resized', False)
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        
        # Determine which image to use (resized or original)
        img_path = None
        if was_resized:
            # Look for resized image: filename_NUMBERmpx.png
            base_filename = os.path.splitext(filename)[0]
            # Generate multiple possible filename patterns to handle different formats
            mpx_str = f"{mpx:.1f}"
            resized_filename = f"{base_filename}_{mpx_str}mpx.png"
            
            # Try to find the file with either format (with or without decimal point)
            alt_mpx_str = mpx_str.replace('.0', '')
            alt_filename = f"{base_filename}_{alt_mpx_str}mpx.png"
            
            img_path = os.path.join(resize_image_path, resized_filename)
            
            # If the first pattern doesn't exist, try the alternative
            if not os.path.exists(img_path):
                alt_path = os.path.join(resize_image_path, alt_filename)
                if os.path.exists(alt_path):
                    img_path = alt_path
                    output.append(f"Found alternative filename pattern: {alt_filename}")
        else:
            # For original images, use the path from image_id
            subfolder = os.path.dirname(target_image)
            img_path = os.path.join(image_path, subfolder, filename)
        
        if not os.path.exists(img_path):
            output.append(f"WARNING: Image not found: {img_path}")
            continue
            
        # Read the image
        img = cv2.imread(img_path)
        if img is None:
            output.append(f"WARNING: Failed to read image: {img_path}")
            continue
            
        # Convert from BGR to RGB for matplotlib
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get ground truth bbox
        gt_bbox_xyxy = item.get('gt_bbox_xyxy_model', None)

        # Convert XYXY format to XYWH format if needed
        gt_bbox = None
        if gt_bbox_xyxy and len(gt_bbox_xyxy) == 4:
            x1, y1, x2, y2 = gt_bbox_xyxy
            gt_bbox = [x1, y1, x2-x1, y2-y1]  # Convert to XYWH format
        
        # Get model prediction point - use pred_point_model_pixels for resized or pred_point_orig_pixels for original
        pred_point = item.get('pred_point_model_pixels')
        
        # Get the center of the ground truth bbox for error calculation
        if gt_bbox:
            x, y, w, h = [int(v) for v in gt_bbox]
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 3)  # Red bbox with thicker line
            gt_center = (int(x + w / 2), int(y + h / 2))
        
        # Draw ground truth bbox (red)
        if gt_bbox:
            cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), (255, 0, 0), 2)  # Red bbox
            
            # Mark center of bbox with a small red cross
            cv2.drawMarker(img, gt_center, (0, 0, 255), cv2.MARKER_CROSS, 20, 3)  # Red X, larger and thicker
        
        # Draw model prediction point (blue)
        if pred_point:
            if isinstance(pred_point, (list, tuple)):
                pred_x, pred_y = int(pred_point[0]), int(pred_point[1])
                cv2.drawMarker(img, (pred_x, pred_y), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 25, 4)  # Blue X, larger and thicker

        if gt_center and pred_point and isinstance(pred_point, (list, tuple)):
            cv2.line(img, gt_center, (int(pred_point[0]), int(pred_point[1])), (0, 255, 0), 2)  # Thicker green line
        
        # Add a small legend directly on the image
        legend_x = 10
        legend_y = img.shape[0] - 100  # Positioned near bottom of image
    
        # Save the annotated image
        output_filename = f"{os.path.splitext(filename)[0]}_{mpx:.1f}mpx_annotated.png"
        output_file = output_dir / output_filename
        
        # Convert back to BGR for OpenCV
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_file), img_bgr)
        
        visualized_images.append(str(output_file))
        output.append(f"Visualization saved to: {output_file}")
    
    if visualized_images:
        output.append("\nVisualization Legend:")
        output.append("Red rectangle: Ground truth bounding box")
        output.append("Red cross: Center of ground truth bounding box")
        output.append("Blue cross: Model prediction point")
    else:
        output.append("No visualizations were created. Please check image paths.")

    return "\n".join(output)

def analyze_dataset_breakdown(data: List[Dict], buckets: List[Tuple[float, float]]) -> str:
    """Analyze performance by dataset if multiple datasets exist."""
    datasets = set(item.get('dataset_name', 'unknown') for item in data)
    
    if len(datasets) <= 1:
        return ""
    
    output = ["\nPER-DATASET PERFORMANCE"]
    output.append("=" * 90)
    
    for dataset in sorted(datasets):
        dataset_items = [item for item in data if item.get('dataset_name') == dataset]
        if not dataset_items:
            continue
            
        output.append(f"\nDataset: {dataset}")
        output.append("-" * 50)
        output.append(f"{'Pixel Bucket':<20} {'Count':>8} {'Accuracy':>10} {'Latency(s)':>12}")
        output.append("-" * 50)
        
        bucket_data = defaultdict(list)
        for item in dataset_items:
            mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
            bucket = get_mpx_bucket(mpx, buckets)
            bucket_data[bucket].append(item)
        
        for bucket_range in buckets:
            bucket_label = get_mpx_bucket(bucket_range[0], buckets)
            metrics = calculate_metrics(bucket_data.get(bucket_label, []))
            if metrics['count'] > 0:
                output.append(f"{bucket_label:<20} {metrics['count']:>8} "
                             f"{metrics['accuracy']:>10.3f} {metrics['avg_latency']:>12.3f}")
    
    return "\n".join(output)

def generate_summary(data: List[Dict]) -> str:
    """Generate executive summary of findings."""
    output = ["\n" + "="*90]
    output.append("EXECUTIVE SUMMARY")
    output.append("="*90)
    
    total_items = len(data)
    resized_items = sum(1 for item in data if item.get('was_resized', False))
    overall_accuracy = (
        sum(1 for item in data if item.get('pred_result', False)) / total_items
        if total_items > 0 else 0
    )
    no_resize_items = [item for item in data if not item.get('was_resized', False)]
    original_accuracy = (
        sum(1 for item in no_resize_items if item.get('pred_result', False)) / len(no_resize_items)
        if no_resize_items else 0
    )

    output.append(f"Total samples analyzed: {total_items}")
    output.append(f"Resized samples: {resized_items} ({resized_items/total_items*100:.1f}%)")
    output.append(f"Overall accuracy: {overall_accuracy:.3f}")
    if no_resize_items:
        output.append(f"Original (no-resize) accuracy: {original_accuracy:.3f}")
    
    # Find best configuration
    mpx_groups = defaultdict(list)
    for item in data:
        mpx = item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0))
        mpx_groups[mpx].append(item)
    
    best_acc = 0
    best_mpx = 0
    best_efficiency = 0
    efficient_mpx = 0
    
    for mpx, items in mpx_groups.items():
        if len(items) > 10:  # Only consider buckets with enough samples
            metrics = calculate_metrics(items)
            if metrics['accuracy'] > best_acc:
                best_acc = metrics['accuracy']
                best_mpx = mpx
            
            if metrics['avg_text_tokens'] > 0:
                efficiency = metrics['accuracy'] / (metrics['avg_latency'] * metrics['avg_gpu_mem'] / 1000)
                if efficiency > best_efficiency:
                    best_efficiency = efficiency
                    efficient_mpx = mpx
    
    if best_mpx > 0:
        output.append(f"\nBest accuracy: {best_acc:.3f} at {best_mpx:.1f}MP")
    if efficient_mpx > 0:
        output.append(f"Most efficient: {efficient_mpx:.1f}MP (best accuracy per compute)")
    
    return "\n".join(output)

def main():
    parser = argparse.ArgumentParser(description='Analyze VLM performance across different image sizes')
    parser.add_argument('--input', '-i', required=True, help='Path to input JSONL file')
    parser.add_argument('--output', '-o', help='Output directory (default: same as input)')
    parser.add_argument('--visualize', '-v', action='store_true', help='Generate visualizations for sample predictions')
    parser.add_argument('--original_image_path', '-oip', help='Path to original images folder (required if --visualize is used)')
    parser.add_argument('--resize_image_path', '-rip', help='Path to resized images folder (required if --visualize is used)')
    parser.add_argument('--seed', type=int, help='Random seed for selecting an image to visualize')
    parser.add_argument('--examples', action='store_true', help='Include illustrative examples section in the report')
    args = parser.parse_args()
    
    # Load data
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file {input_path} does not exist")
        return 1
    
    data = load_jsonl(input_path)
    print(f"Loaded {len(data)} samples from {input_path}")
    
    # Define megapixel buckets
    buckets = DEFAULT_BUCKETS
    
    # Run all analyses
    results = []
    
    # Executive summary first
    results.append(generate_summary(data))
    
    # Core analyses
    results.append(analyze_by_buckets(data, buckets, mode='all'))
    results.append(analyze_by_buckets(data, buckets, mode='resize_only'))
    results.append(analyze_by_buckets(data, buckets, mode='no_resize'))
    results.append(analyze_resize_impact(data))
    
    # Additional insights
    results.append(analyze_pixel_error(data, buckets))
    results.append(analyze_scaling_laws(data))
    results.append(analyze_dataset_breakdown(data, buckets))

    if args.examples:
        results.append(select_illustrative_examples(data, buckets))

    if args.visualize:
        if not args.original_image_path or not args.resize_image_path:
            print("ERROR: --image_path and --resize_image_path are required when using --visualize")
            return 1
            
        # Create the visualizations in the same directory as the output
        output_dir = output_dir if args.output else input_path.parent
        results.append(visualize_predictions(data, args.original_image_path, args.resize_image_path, output_dir, args.seed))

    # Combine all results
    full_report = "\n".join(filter(None, results))
    
    # Save results
    output_dir = Path(args.output) if args.output else input_path.parent
    output_dir = output_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / f"{input_path.stem}_analysis.txt"
    with open(output_file, 'w') as f:
        f.write(full_report)
    
    # Also print to console
    print(full_report)
    print(f"\nAnalysis saved to: {output_file}")
    
    # Save detailed JSON report for further processing
    json_output = output_dir / f"{input_path.stem}_analysis.json"
    detailed_report = {
        'total_samples': len(data),
        'buckets': {},
        'resize_impact': {},
        'summary': {
            'overall_accuracy': sum(1 for item in data if item.get('pred_result', False)) / len(data) if data else 0,
            'total_resized': sum(1 for item in data if item.get('was_resized', False))
        }
    }
    
    # Add bucket data to JSON
    for bucket_range in buckets:
        bucket_label = get_mpx_bucket(bucket_range[0], buckets)
        bucket_items = [item for item in data 
                       if get_mpx_bucket(item.get('resized_mpx_bucket', item.get('original_mpx_bucket', 0)), buckets) == bucket_label]
        if bucket_items:
            detailed_report['buckets'][bucket_label] = calculate_metrics(bucket_items)
    
    with open(json_output, 'w') as f:
        json.dump(detailed_report, f, indent=2)
    
    print(f"Detailed JSON report saved to: {json_output}")
    
    return 0

if __name__ == "__main__":
    exit(main())