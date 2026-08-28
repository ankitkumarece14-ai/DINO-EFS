#!/usr/bin/env python3
"""
Pi 5 Plant Disease Inference - FP32/FP16 only
With Confusion Matrix and Macro F1
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import onnxruntime as ort
from torchvision import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)
import psutil


def get_test_samples(data_dir, num_samples=5000):
    """Get test samples"""
    dataset = datasets.ImageFolder(root=data_dir)
    samples = dataset.samples
    targets = [s[1] for s in samples]
    
    train, temp = train_test_split(samples, test_size=0.30, stratify=targets, random_state=42)
    temp_targets = [s[1] for s in temp]
    val, test = train_test_split(temp, test_size=0.5, stratify=temp_targets, random_state=42)
    
    if num_samples < len(test):
        import random
        random.seed(42)
        test = random.sample(test, num_samples)
    
    return test, dataset.classes


def transform_image(path):
    """Preprocess image"""
    img = Image.open(path).convert('RGB')
    img = img.resize((256, 256))
    img = img.crop((16, 16, 240, 240))
    
    img = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0).astype(np.float32)


def load_model(model_path):
    """Load ONNX model"""
    print(f"Loading: {os.path.basename(model_path)}")
    
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    
    session = ort.InferenceSession(
        model_path, 
        sess_options, 
        providers=['CPUExecutionProvider']
    )
    
    input_name = session.get_inputs()[0].name
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    print(f"  Size: {size_mb:.2f} MB")
    return session, input_name, size_mb


def benchmark(session, input_name, runs=100):
    """Benchmark latency"""
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    for _ in range(10):
        session.run(None, {input_name: dummy})
    
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)
    
    times = np.array(times)
    return {
        'mean_ms': round(np.mean(times), 2),
        'p50_ms': round(np.percentile(times, 50), 2),
        'p95_ms': round(np.percentile(times, 95), 2),
        'fps': round(1000 / np.mean(times), 1)
    }


def plot_confusion_matrix(y_true, y_pred, class_names, output_path, precision_name):
    """Plot and save confusion matrix"""
    print("\nGenerating confusion matrix...")
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize for better visualization
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm_norm, 
        annot=True, 
        fmt='.2f', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 6}
    )
    plt.title(f'Confusion Matrix - {precision_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def evaluate(session, input_name, test_samples, class_names, output_dir, precision_name):
    """Evaluate on test set with confusion matrix"""
    print(f"Evaluating {len(test_samples)} images...")
    
    preds, labels, times = [], [], []
    process = psutil.Process()
    
    for i, (path, label) in enumerate(test_samples):
        img = transform_image(path)
        
        t0 = time.perf_counter()
        output = session.run(None, {input_name: img})[0]
        t1 = time.perf_counter()
        
        pred = int(np.argmax(output[0]))
        
        preds.append(pred)
        labels.append(label)
        times.append((t1 - t0) * 1000)
        
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(test_samples)} done")
    
    ram_mb = process.memory_info().rss / (1024 * 1024)
    
    # Metrics - WEIGHTED and MACRO
    metrics = {
        'accuracy': round(accuracy_score(labels, preds) * 100, 2),
        'precision_weighted': round(precision_score(labels, preds, average='weighted', zero_division=0) * 100, 2),
        'recall_weighted': round(recall_score(labels, preds, average='weighted', zero_division=0) * 100, 2),
        'f1_weighted': round(f1_score(labels, preds, average='weighted', zero_division=0) * 100, 2),
        # MACRO F1
        'precision_macro': round(precision_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'recall_macro': round(recall_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'f1_macro': round(f1_score(labels, preds, average='macro', zero_division=0) * 100, 2),
        'avg_time_ms': round(np.mean(times), 2),
        'ram_mb': round(ram_mb, 2)
    }
    
    # Confusion matrix
    cm_path = os.path.join(output_dir, f'confusion_matrix_{precision_name.lower()}.png')
    plot_confusion_matrix(labels, preds, class_names, cm_path, precision_name)
    
    # Classification report
    report = classification_report(labels, preds, target_names=class_names, zero_division=0)
    report_path = os.path.join(output_dir, f'classification_report_{precision_name.lower()}.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Saved: {report_path}")
    
    return metrics, labels, preds


def main():
    # CONFIG - UPDATE THESE
    MODEL_PATH = r"C:\Users\nielitpatna\Desktop\plant\plant\onnx_cnn_attention\cnn_attention_fp32.onnx"
    DATA_DIR = r"C:\Users\nielitpatna\Desktop\plant\PlantVillage\test"
    NUM_TEST = 2000
    OUTPUT_DIR = './pi5_results'
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    precision_name = 'FP16' if 'fp16' in MODEL_PATH.lower() else 'FP32'
    
    print("="*70)
    print("PLANT DISEASE INFERENCE - FP32/FP16")
    print("="*70)
    print(f"Model: {os.path.basename(MODEL_PATH)}")
    print(f"Data: {DATA_DIR}")
    
    if 'int8' in MODEL_PATH.lower():
        print("\nWARNING: INT8 not supported! Use FP32 or FP16.")
        return
    
    # Load
    session, input_name, size_mb = load_model(MODEL_PATH)
    
    # Get data
    test_samples, class_names = get_test_samples(DATA_DIR, NUM_TEST)
    print(f"Classes: {len(class_names)}, Test samples: {len(test_samples)}")
    
    # Benchmark
    print("\nBenchmarking...")
    bench = benchmark(session, input_name)
    
    # Evaluate with confusion matrix
    print()
    metrics, y_true, y_pred = evaluate(
        session, input_name, test_samples, class_names, 
        OUTPUT_DIR, precision_name
    )
    
    # Results table
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"{'Model Size':<25} {size_mb:.2f} MB")
    print(f"{'Accuracy':<25} {metrics['accuracy']:.2f}%")
    print("-"*70)
    print("WEIGHTED METRICS:")
    print(f"  {'Precision':<23} {metrics['precision_weighted']:.2f}%")
    print(f"  {'Recall':<23} {metrics['recall_weighted']:.2f}%")
    print(f"  {'F1 Score':<23} {metrics['f1_weighted']:.2f}%")
    print("-"*70)
    print("MACRO METRICS (per-class average):")
    print(f"  {'Precision (Macro)':<23} {metrics['precision_macro']:.2f}%")
    print(f"  {'Recall (Macro)':<23} {metrics['recall_macro']:.2f}%")
    print(f"  {'F1 Score (Macro)':<23} {metrics['f1_macro']:.2f}%")
    print("-"*70)
    print("LATENCY:")
    print(f"  {'Mean':<23} {bench['mean_ms']:.2f} ms")
    print(f"  {'P50':<23} {bench['p50_ms']:.2f} ms")
    print(f"  {'P95':<23} {bench['p95_ms']:.2f} ms")
    print(f"  {'Throughput':<23} {bench['fps']:.1f} FPS")
    print(f"  {'Test Avg Time':<23} {metrics['avg_time_ms']:.2f} ms")
    print(f"{'RAM Usage':<25} {metrics['ram_mb']:.2f} MB")
    print("="*70)
    
    # Save JSON
    results = {
        'model': os.path.basename(MODEL_PATH),
        'precision': precision_name,
        'size_mb': size_mb,
        'num_classes': len(class_names),
        'num_test_samples': NUM_TEST,
        **metrics,
        **bench,
        'class_names': class_names
    }
    
    json_path = os.path.join(OUTPUT_DIR, f'results_{precision_name.lower()}.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAll results saved to: {OUTPUT_DIR}/")
    print(f"  - results_{precision_name.lower()}.json")
    print(f"  - confusion_matrix_{precision_name.lower()}.png")
    print(f"  - classification_report_{precision_name.lower()}.txt")


if __name__ == '__main__':
    main()