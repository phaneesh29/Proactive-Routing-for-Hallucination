"""
Test 1k balanced dataset with and without temperature calibration
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from confidence_estimation import ConfidencePredictor


def apply_temperature(prob: float, temperature: float) -> float:
    """Apply learned temperature to a scalar probability."""
    prob = float(np.clip(prob, 1e-6, 1 - 1e-6))
    logit = np.log(prob / (1 - prob))
    scaled_logit = logit / max(temperature, 1e-6)
    return 1 / (1 + np.exp(-scaled_logit))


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
    
    for thresh in thresholds:
        predictions = (confidences < thresh).astype(int)
        f1 = f1_score(ground_truth, predictions, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    return best_threshold, best_f1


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
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'confusion_matrix': (tn, fp, fn, tp),
        'ece': cal_metrics['ece'],
        'mce': cal_metrics['mce']
    }


def main():
    print("="*80)
    print("TEMPERATURE CALIBRATION TEST ON 1K BALANCED DATASET")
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
    
    temperature = checkpoint.get('temperature', 1.0)
    print(f"Learned temperature: {temperature:.4f}")
    
    # Get predictions
    raw_confidences = []
    calibrated_confidences = []
    ground_truth = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            
            raw_confidences.append(conf)
            calibrated_confidences.append(apply_temperature(conf, temperature))
            
            # Ground truth: 1 for hallucination, 0 for reliable
            ground_truth.append(1 if test_data['labels'][i] < 0.3 else 0)
    
    raw_confidences = np.array(raw_confidences)
    calibrated_confidences = np.array(calibrated_confidences)
    ground_truth = np.array(ground_truth)
    
    # Count hallucinations vs reliable
    n_hallucinations = np.sum(ground_truth == 1)
    n_reliable = np.sum(ground_truth == 0)
    print(f"\nDataset composition:")
    print(f"  Hallucinations: {n_hallucinations} ({n_hallucinations/len(ground_truth)*100:.1f}%)")
    print(f"  Reliable:       {n_reliable} ({n_reliable/len(ground_truth)*100:.1f}%)")
    
    # WITHOUT TEMPERATURE CALIBRATION
    print("\n" + "="*80)
    print("WITHOUT TEMPERATURE CALIBRATION (Raw Confidences)")
    print("="*80)
    
    opt_thresh_raw, opt_f1_raw = find_optimal_threshold(raw_confidences, ground_truth)
    results_raw = evaluate_at_threshold(raw_confidences, ground_truth, opt_thresh_raw)
    
    print(f"\nOptimal Threshold: {opt_thresh_raw:.3f}")
    print(f"F1 Score:          {results_raw['f1']:.4f}")
    print(f"Precision:         {results_raw['precision']:.4f}")
    print(f"Recall:            {results_raw['recall']:.4f}")
    print(f"False Positive Rate: {results_raw['fpr']:.4f}")
    
    tn, fp, fn, tp = results_raw['confusion_matrix']
    print(f"\nConfusion Matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    print(f"\nConfidence Statistics:")
    print(f"  Mean: {raw_confidences.mean():.3f}, Std: {raw_confidences.std():.3f}")
    print(f"  Min: {raw_confidences.min():.3f}, Max: {raw_confidences.max():.3f}")
    print(f"  Hallucinations - Mean: {raw_confidences[ground_truth==1].mean():.3f}")
    print(f"  Reliable       - Mean: {raw_confidences[ground_truth==0].mean():.3f}")
    
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {results_raw['ece']:.4f}  (Expected Calibration Error)")
    print(f"  MCE: {results_raw['mce']:.4f}  (Maximum Calibration Error)")
    
    # WITH TEMPERATURE CALIBRATION
    print("\n" + "="*80)
    print(f"WITH TEMPERATURE CALIBRATION (T={temperature:.4f})")
    print("="*80)
    
    opt_thresh_cal, opt_f1_cal = find_optimal_threshold(calibrated_confidences, ground_truth)
    results_cal = evaluate_at_threshold(calibrated_confidences, ground_truth, opt_thresh_cal)
    
    print(f"\nOptimal Threshold: {opt_thresh_cal:.3f}")
    print(f"F1 Score:          {results_cal['f1']:.4f}")
    print(f"Precision:         {results_cal['precision']:.4f}")
    print(f"Recall:            {results_cal['recall']:.4f}")
    print(f"False Positive Rate: {results_cal['fpr']:.4f}")
    
    tn, fp, fn, tp = results_cal['confusion_matrix']
    print(f"\nConfusion Matrix:  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    print(f"\nConfidence Statistics:")
    print(f"  Mean: {calibrated_confidences.mean():.3f}, Std: {calibrated_confidences.std():.3f}")
    print(f"  Min: {calibrated_confidences.min():.3f}, Max: {calibrated_confidences.max():.3f}")
    print(f"  Hallucinations - Mean: {calibrated_confidences[ground_truth==1].mean():.3f}")
    print(f"  Reliable       - Mean: {calibrated_confidences[ground_truth==0].mean():.3f}")
    
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {results_cal['ece']:.4f}  (Expected Calibration Error)")
    print(f"  MCE: {results_cal['mce']:.4f}  (Maximum Calibration Error)")
    
    print(f"\nDistribution (Calibrated):")
    print(f"  < 0.01: {np.sum(calibrated_confidences < 0.01)} ({np.sum(calibrated_confidences < 0.01)/len(calibrated_confidences)*100:.1f}%)")
    print(f"  < 0.1:  {np.sum(calibrated_confidences < 0.1)} ({np.sum(calibrated_confidences < 0.1)/len(calibrated_confidences)*100:.1f}%)")
    print(f"  0.1-0.9: {np.sum((calibrated_confidences >= 0.1) & (calibrated_confidences <= 0.9))} ({np.sum((calibrated_confidences >= 0.1) & (calibrated_confidences <= 0.9))/len(calibrated_confidences)*100:.1f}%)")
    print(f"  > 0.9:  {np.sum(calibrated_confidences > 0.9)} ({np.sum(calibrated_confidences > 0.9)/len(calibrated_confidences)*100:.1f}%)")
    
    # COMPARISON
    print("\n" + "="*80)
    print("IMPROVEMENTS WITH TEMPERATURE CALIBRATION")
    print("="*80)
    
    f1_diff = results_cal['f1'] - results_raw['f1']
    prec_diff = results_cal['precision'] - results_raw['precision']
    recall_diff = results_cal['recall'] - results_raw['recall']
    fpr_diff = results_raw['fpr'] - results_cal['fpr']  # Note: reduction is good
    ece_diff = results_raw['ece'] - results_cal['ece']  # Note: reduction is good
    
    tn_raw, fp_raw, fn_raw, tp_raw = results_raw['confusion_matrix']
    tn_cal, fp_cal, fn_cal, tp_cal = results_cal['confusion_matrix']
    
    print(f"\n{'✅' if f1_diff > 0 else '⚠️ '} F1 Score:        {f1_diff:+.4f} ({results_raw['f1']:.4f} → {results_cal['f1']:.4f})")
    print(f"{'✅' if prec_diff > 0 else '⚠️ '} Precision:       {prec_diff:+.4f} ({results_raw['precision']:.4f} → {results_cal['precision']:.4f})")
    print(f"{'✅' if recall_diff > 0 else '⚠️ '} Recall:          {recall_diff:+.4f} ({results_raw['recall']:.4f} → {results_cal['recall']:.4f})")
    print(f"{'✅' if fpr_diff > 0 else '⚠️ '} FPR reduced:     {fpr_diff:+.4f} ({results_raw['fpr']:.4f} → {results_cal['fpr']:.4f})")
    print(f"{'✅' if ece_diff > 0 else '⚠️ '} ECE improved:    {ece_diff:+.4f} ({results_raw['ece']:.4f} → {results_cal['ece']:.4f})")
    
    if ece_diff > 0:
        ece_percent_improvement = (ece_diff / results_raw['ece'] * 100)
        print(f"   ({ece_percent_improvement:.1f}% better calibration)")
    
    print(f"\n{'✅' if (fp_cal < fp_raw) else '⚠️ '} False Positives: {fp_cal - fp_raw:+d} ({fp_raw} → {fp_cal})")
    print(f"{'✅' if (fn_cal < fn_raw) else '⚠️ '} False Negatives: {fn_cal - fn_raw:+d} ({fn_raw} → {fn_cal})")
    
    print("\n" + "="*80)
    print("RECOMMENDATION:")
    print("="*80)
    
    if results_cal['f1'] > results_raw['f1'] and results_cal['ece'] < results_raw['ece']:
        print("✅ USE TEMPERATURE CALIBRATION - Better F1 score and calibration!")
    elif results_cal['ece'] < results_raw['ece'] * 0.7:  # 30% improvement
        print("✅ USE TEMPERATURE CALIBRATION - Significantly better calibration!")
    else:
        print("⚠️  Temperature calibration shows mixed results on this dataset")
    
    print("="*80)


if __name__ == '__main__':
    main()
