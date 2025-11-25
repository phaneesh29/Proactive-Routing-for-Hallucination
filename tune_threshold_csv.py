"""
Threshold Tuning for CSV-based Model
Finds optimal confidence threshold using similarity-based binary labels
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, 
    precision_recall_curve, 
    auc,
    f1_score,
    confusion_matrix,
    precision_score,
    recall_score
)
from confidence_estimation import ProjectionNetwork, ConfidencePredictor


def tune_csv_threshold(
    test_path='data/test_data_csv.pt',
    model_path='models/confidence_model.pt',
    similarity_threshold=0.8,
    save_plot=True
):
    """
    Find optimal confidence threshold for CSV-based model.
    
    Args:
        test_path: Path to test data
        model_path: Path to trained model
        similarity_threshold: Threshold for converting similarity to binary labels
        save_plot: Whether to save analysis plots
    """
    print("="*80)
    print("CSV MODEL - THRESHOLD TUNING")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load(test_path)
    print(f"\nTest examples: {len(test_data['queries'])}")
    
    # Load model
    projection_net = ProjectionNetwork(input_dim=960, output_dim=384).to(device)
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    projection_net.load_state_dict(checkpoint['projection_network_state'])
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    
    projection_net.eval()
    confidence_predictor.eval()
    
    print(f"✓ Model loaded (epoch {checkpoint['epoch']}, val_loss {checkpoint['val_loss']:.4f})")
    print(f"✓ Similarity threshold for ground truth: {similarity_threshold}\n")
    
    # Get predictions and ground truth
    confidences = []
    ground_truth = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            confidences.append(conf)
            
            # Ground truth from similarity score
            similarity = test_data['labels'][i]
            true_label = 1 if similarity < similarity_threshold else 0
            ground_truth.append(true_label)
    
    confidences = np.array(confidences)
    ground_truth = np.array(ground_truth)
    
    print(f"Ground truth distribution:")
    print(f"  Hallucinations (1): {ground_truth.sum()}")
    print(f"  Reliable (0):       {len(ground_truth) - ground_truth.sum()}\n")
    
    # Test thresholds from min to max confidence
    thresholds = np.linspace(confidences.min(), confidences.max(), 100)
    
    best_f1 = 0
    best_threshold = 0
    results = []
    
    for thresh in thresholds:
        predictions = (confidences < thresh).astype(int)
        
        if len(np.unique(predictions)) < 2:  # Skip if all same prediction
            continue
            
        f1 = f1_score(ground_truth, predictions, zero_division=0)
        precision = precision_score(ground_truth, predictions, zero_division=0)
        recall = recall_score(ground_truth, predictions, zero_division=0)
        
        cm = confusion_matrix(ground_truth, predictions)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        results.append({
            'threshold': thresh,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'fpr': fpr
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    # Get best results
    best_predictions = (confidences < best_threshold).astype(int)
    best_precision = precision_score(ground_truth, best_predictions, zero_division=0)
    best_recall = recall_score(ground_truth, best_predictions, zero_division=0)
    cm = confusion_matrix(ground_truth, best_predictions)
    tn, fp, fn, tp = cm.ravel()
    best_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # ROC and PR curves
    inverted_confidences = 1 - confidences
    fpr_curve, tpr_curve, _ = roc_curve(ground_truth, inverted_confidences)
    roc_auc = auc(fpr_curve, tpr_curve)
    
    precision_curve, recall_curve, _ = precision_recall_curve(ground_truth, inverted_confidences)
    pr_auc = auc(recall_curve, precision_curve)
    
    # Print results
    print("OPTIMAL THRESHOLD FOUND:")
    print("-"*80)
    print(f"Best Confidence Threshold:    {best_threshold:.3f}")
    print(f"F1 Score:                     {best_f1:.3f}")
    print(f"Precision:                    {best_precision:.3f}")
    print(f"Recall:                       {best_recall:.3f}")
    print(f"False Positive Rate (FPR):    {best_fpr:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"\nROC AUC: {roc_auc:.3f}")
    print(f"PR AUC:  {pr_auc:.3f}")
    print("="*80 + "\n")
    
    # Save plot
    if save_plot and len(results) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # F1 vs Threshold
        ax = axes[0, 0]
        threshs = [r['threshold'] for r in results]
        f1s = [r['f1'] for r in results]
        ax.plot(threshs, f1s, 'b-', linewidth=2)
        ax.axvline(best_threshold, color='r', linestyle='--', label=f'Best: {best_threshold:.3f}')
        ax.set_xlabel('Confidence Threshold', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('F1 Score vs Confidence Threshold', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Precision/Recall vs Threshold
        ax = axes[0, 1]
        precisions = [r['precision'] for r in results]
        recalls = [r['recall'] for r in results]
        ax.plot(threshs, precisions, 'g-', linewidth=2, label='Precision')
        ax.plot(threshs, recalls, 'b-', linewidth=2, label='Recall')
        ax.axvline(best_threshold, color='r', linestyle='--', label=f'Best: {best_threshold:.3f}')
        ax.set_xlabel('Confidence Threshold', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Precision & Recall vs Threshold', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # ROC Curve
        ax = axes[1, 0]
        ax.plot(fpr_curve, tpr_curve, 'b-', linewidth=2, label=f'ROC (AUC={roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
        ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        ax = axes[1, 1]
        ax.plot(recall_curve, precision_curve, 'b-', linewidth=2, label=f'PR (AUC={pr_auc:.3f})')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = 'threshold_tuning_csv.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved analysis plot to {plot_path}\n")
        plt.close()
    
    return {
        'best_threshold': best_threshold,
        'f1': best_f1,
        'precision': best_precision,
        'recall': best_recall,
        'fpr': best_fpr,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='CSV Threshold Tuning')
    parser.add_argument('--test_path', type=str, default='data/test_data_csv.pt')
    parser.add_argument('--model_path', type=str, default='models/confidence_model.pt')
    parser.add_argument('--similarity_threshold', type=float, default=0.8,
                       help='Threshold for converting similarity to binary label')
    parser.add_argument('--no_plot', action='store_true', help='Disable plot generation')
    
    args = parser.parse_args()
    
    tune_csv_threshold(
        args.test_path,
        args.model_path,
        args.similarity_threshold,
        save_plot=not args.no_plot
    )


if __name__ == "__main__":
    main()
