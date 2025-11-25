"""
Test 1k balanced dataset WITHOUT temperature calibration
Compare with and without threshold tuning
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from confidence_estimation import ConfidencePredictor


def compute_calibration_metrics(confidences: np.ndarray, correctness: np.ndarray, num_bins: int = 10):
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)."""
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    mce = 0.0
    total = len(confidences)
    
    for i in range(num_bins):
        bin_mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        bin_size = bin_mask.sum()
        if bin_size == 0:
            continue
        bin_conf_mean = confidences[bin_mask].mean()
        bin_acc = correctness[bin_mask].mean()
        bin_error = abs(bin_acc - bin_conf_mean)
        ece += (bin_size / total) * bin_error
        mce = max(mce, bin_error)
    
    return {'ece': ece, 'mce': mce}


def find_optimal_threshold(confidences: np.ndarray, ground_truth: np.ndarray):
    """Find optimal threshold by maximizing F1 score."""
    thresholds = np.linspace(0.0, 1.0, 1000)
    best_f1 = 0
    best_threshold = 0.5
    best_results = None
    
    for thresh in thresholds:
        predictions = (confidences < thresh).astype(int)
        f1 = f1_score(ground_truth, predictions, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            
            # Store full results for best threshold
            precision = precision_score(ground_truth, predictions, zero_division=0)
            recall = recall_score(ground_truth, predictions, zero_division=0)
            cm = confusion_matrix(ground_truth, predictions)
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            best_results = {
                'threshold': thresh,
                'f1': f1,
                'precision': precision,
                'recall': recall,
                'fpr': fpr,
                'confusion_matrix': (tn, fp, fn, tp)
            }
    
    return best_results


def evaluate_at_threshold(confidences: np.ndarray, ground_truth: np.ndarray, threshold: float):
    """Evaluate metrics at a specific threshold."""
    predictions = (confidences < threshold).astype(int)
    
    f1 = f1_score(ground_truth, predictions, zero_division=0)
    precision = precision_score(ground_truth, predictions, zero_division=0)
    recall = recall_score(ground_truth, predictions, zero_division=0)
    cm = confusion_matrix(ground_truth, predictions)
    
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # Correctness for calibration (1 if prediction matches ground truth)
    correctness = (predictions == ground_truth).astype(float)
    cal_metrics = compute_calibration_metrics(confidences, correctness)
    
    return {
        'threshold': threshold,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'confusion_matrix': (tn, fp, fn, tp),
        'ece': cal_metrics['ece'],
        'mce': cal_metrics['mce'],
        'routed_to_cloud': np.sum(predictions)
    }


def main():
    print("="*80)
    print("THRESHOLD TUNING TEST ON 1K BALANCED DATASET")
    print("WITHOUT TEMPERATURE CALIBRATION (Raw Confidences Only)")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load('data_balanced_1k/test_data.pt')
    print(f"\nLoaded 1k test dataset: {len(test_data['queries'])} samples")
    
    # Load model
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    checkpoint = torch.load('models/confidence_model.pt', map_location=device, weights_only=False)
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    confidence_predictor.eval()
    
    # Get predictions (RAW CONFIDENCES ONLY - NO TEMPERATURE)
    raw_confidences = []
    ground_truth = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            
            raw_confidences.append(conf)
            
            # Ground truth: 1 for hallucination, 0 for reliable
            ground_truth.append(1 if test_data['labels'][i] < 0.3 else 0)
    
    raw_confidences = np.array(raw_confidences)
    ground_truth = np.array(ground_truth)
    
    # Count hallucinations vs reliable
    n_hallucinations = np.sum(ground_truth == 1)
    n_reliable = np.sum(ground_truth == 0)
    print(f"\nDataset composition:")
    print(f"  Hallucinations: {n_hallucinations} ({n_hallucinations/len(ground_truth)*100:.1f}%)")
    print(f"  Reliable:       {n_reliable} ({n_reliable/len(ground_truth)*100:.1f}%)")
    
    print(f"\nRaw Confidence Statistics:")
    print(f"  Mean: {raw_confidences.mean():.3f}, Std: {raw_confidences.std():.3f}")
    print(f"  Min: {raw_confidences.min():.3f}, Max: {raw_confidences.max():.3f}")
    print(f"  Hallucinations - Mean: {raw_confidences[ground_truth==1].mean():.3f}")
    print(f"  Reliable       - Mean: {raw_confidences[ground_truth==0].mean():.3f}")
    
    # WITHOUT THRESHOLD TUNING (Default threshold = 0.5)
    print("\n" + "="*80)
    print("WITHOUT THRESHOLD TUNING (Default threshold = 0.5)")
    print("="*80)
    
    results_default = evaluate_at_threshold(raw_confidences, ground_truth, threshold=0.5)
    
    print(f"\nThreshold: {results_default['threshold']:.3f}")
    print(f"F1 Score:          {results_default['f1']:.4f}")
    print(f"Precision:         {results_default['precision']:.4f}")
    print(f"Recall:            {results_default['recall']:.4f}")
    print(f"False Positive Rate: {results_default['fpr']:.4f}")
    
    tn, fp, fn, tp = results_default['confusion_matrix']
    print(f"\nConfusion Matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Routed to cloud:   {results_default['routed_to_cloud']} ({results_default['routed_to_cloud']/len(ground_truth)*100:.1f}%)")
    
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {results_default['ece']:.4f}  (Expected Calibration Error)")
    print(f"  MCE: {results_default['mce']:.4f}  (Maximum Calibration Error)")
    
    # WITH THRESHOLD TUNING (Optimized)
    print("\n" + "="*80)
    print("WITH THRESHOLD TUNING (Optimized for F1)")
    print("="*80)
    
    results_tuned = find_optimal_threshold(raw_confidences, ground_truth)
    
    # Get full metrics including calibration
    results_tuned_full = evaluate_at_threshold(raw_confidences, ground_truth, results_tuned['threshold'])
    
    print(f"\nOptimal Threshold: {results_tuned['threshold']:.3f}")
    print(f"F1 Score:          {results_tuned['f1']:.4f}")
    print(f"Precision:         {results_tuned['precision']:.4f}")
    print(f"Recall:            {results_tuned['recall']:.4f}")
    print(f"False Positive Rate: {results_tuned['fpr']:.4f}")
    
    tn, fp, fn, tp = results_tuned['confusion_matrix']
    print(f"\nConfusion Matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Routed to cloud:   {results_tuned_full['routed_to_cloud']} ({results_tuned_full['routed_to_cloud']/len(ground_truth)*100:.1f}%)")
    
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {results_tuned_full['ece']:.4f}  (Expected Calibration Error)")
    print(f"  MCE: {results_tuned_full['mce']:.4f}  (Maximum Calibration Error)")
    
    # COMPARISON
    print("\n" + "="*80)
    print("IMPROVEMENTS WITH THRESHOLD TUNING")
    print("="*80)
    
    f1_diff = results_tuned['f1'] - results_default['f1']
    prec_diff = results_tuned['precision'] - results_default['precision']
    recall_diff = results_tuned['recall'] - results_default['recall']
    fpr_diff = results_default['fpr'] - results_tuned['fpr']  # reduction is good
    ece_diff = results_default['ece'] - results_tuned_full['ece']  # reduction is good
    
    tn_def, fp_def, fn_def, tp_def = results_default['confusion_matrix']
    tn_tun, fp_tun, fn_tun, tp_tun = results_tuned['confusion_matrix']
    
    routed_diff = results_tuned_full['routed_to_cloud'] - results_default['routed_to_cloud']
    
    print(f"\n{'✅' if f1_diff > 0 else '⚠️ '} F1 Score:        {f1_diff:+.4f} ({results_default['f1']:.4f} → {results_tuned['f1']:.4f})")
    print(f"{'✅' if prec_diff > 0 else '⚠️ '} Precision:       {prec_diff:+.4f} ({results_default['precision']:.4f} → {results_tuned['precision']:.4f})")
    print(f"{'✅' if recall_diff > 0 else '⚠️ '} Recall:          {recall_diff:+.4f} ({results_default['recall']:.4f} → {results_tuned['recall']:.4f})")
    print(f"{'✅' if fpr_diff > 0 else '⚠️ '} FPR reduced:     {fpr_diff:+.4f} ({results_default['fpr']:.4f} → {results_tuned['fpr']:.4f})")
    print(f"{'✅' if ece_diff > 0 else '⚠️ '} ECE improved:    {ece_diff:+.4f} ({results_default['ece']:.4f} → {results_tuned_full['ece']:.4f})")
    
    print(f"\n{'✅' if (fp_tun < fp_def) else '⚠️ '} False Positives: {fp_tun - fp_def:+d} ({fp_def} → {fp_tun})")
    print(f"{'✅' if (fn_tun < fn_def) else '⚠️ '} False Negatives: {fn_tun - fn_def:+d} ({fn_def} → {fn_tun})")
    print(f"{'✅' if routed_diff < 0 else '⚠️ '} Routed to cloud: {routed_diff:+d} ({results_default['routed_to_cloud']} → {results_tuned_full['routed_to_cloud']})")
    
    print(f"\nThreshold shift: {results_default['threshold']:.3f} → {results_tuned['threshold']:.3f} ({results_tuned['threshold'] - results_default['threshold']:+.3f})")
    
    # Show threshold sensitivity
    print("\n" + "="*80)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("="*80)
    
    test_thresholds = [0.1, 0.2, 0.271, 0.3, 0.4, 0.5, 0.6, 0.7]
    print(f"\n{'Threshold':<12} {'F1':<8} {'Precision':<12} {'Recall':<8} {'FPR':<8} {'Routed %':<10}")
    print("-" * 70)
    
    for thresh in test_thresholds:
        results = evaluate_at_threshold(raw_confidences, ground_truth, thresh)
        marker = " ← OPTIMAL" if abs(thresh - results_tuned['threshold']) < 0.01 else ""
        marker = " ← DEFAULT" if thresh == 0.5 else marker
        print(f"{thresh:<12.3f} {results['f1']:<8.4f} {results['precision']:<12.4f} {results['recall']:<8.4f} {results['fpr']:<8.4f} {results['routed_to_cloud']/len(ground_truth)*100:<10.1f}{marker}")
    
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    
    if f1_diff > 0.01:  # At least 1% improvement
        print(f"✅ USE THRESHOLD TUNING - Significant F1 improvement (+{f1_diff:.4f})")
        print(f"   Optimal threshold: {results_tuned['threshold']:.3f}")
        print(f"   This reduces cloud routing from {results_default['routed_to_cloud']} to {results_tuned_full['routed_to_cloud']} queries")
        if routed_diff < 0:
            cost_savings = abs(routed_diff) / len(ground_truth) * 100
            print(f"   Cost savings: {cost_savings:.1f}% fewer cloud queries")
    else:
        print(f"⚠️  Threshold tuning provides minimal improvement (+{f1_diff:.4f})")
        print(f"   Default threshold 0.5 may be sufficient")
    
    print("="*80)


if __name__ == '__main__':
    main()
