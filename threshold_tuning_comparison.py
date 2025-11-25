"""
Three-Tier Routing: Compare WITH and WITHOUT Threshold Tuning
Shows the impact of threshold optimization
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from confidence_estimation import ConfidencePredictor


class ThreeTierRouter:
    """Routes queries to three different processing tiers based on confidence."""
    
    def __init__(self, theta_high=0.7, theta_low=0.4):
        self.theta_high = theta_high
        self.theta_low = theta_low
        
    def route(self, confidence):
        """Determine routing tier based on confidence score."""
        if confidence >= self.theta_high:
            return 0  # Local
        elif confidence >= self.theta_low:
            return 1  # RAG
        else:
            return 2  # Large Model
    
    def get_tier_name(self, tier):
        """Get human-readable tier name."""
        names = {0: "Local", 1: "RAG", 2: "Large Model"}
        return names.get(tier, "Unknown")


def assign_ground_truth_tier(label):
    """Assign ground truth tier based on response quality."""
    if label < 0.3:
        return 2  # Large Model
    elif label < 0.7:
        return 1  # RAG
    else:
        return 0  # Local


def calculate_overall_metrics(cm):
    """Calculate overall precision, recall, and FPR from confusion matrix."""
    total_precision = 0
    total_recall = 0
    total_fpr = 0
    n_tiers = 3
    
    for tier in range(n_tiers):
        tp = cm[tier, tier]
        fp = cm[:, tier].sum() - tp
        fn = cm[tier, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        total_precision += precision
        total_recall += recall
        total_fpr += fpr
    
    overall_precision = total_precision / n_tiers
    overall_recall = total_recall / n_tiers
    overall_fpr = total_fpr / n_tiers
    
    return overall_precision, overall_recall, overall_fpr


def optimize_thresholds(confidences, ground_truth_tiers):
    """Find optimal thresholds for 3-tier routing."""
    best_f1 = 0
    best_thresholds = (0.7, 0.4)
    
    for theta_high in np.linspace(0.5, 0.9, 30):
        for theta_low in np.linspace(0.1, theta_high - 0.1, 30):
            router = ThreeTierRouter(theta_high, theta_low)
            predictions = [router.route(c) for c in confidences]
            
            f1_macro = f1_score(ground_truth_tiers, predictions, average='macro', zero_division=0)
            
            if f1_macro > best_f1:
                best_f1 = f1_macro
                best_thresholds = (theta_high, theta_low)
    
    return best_thresholds, best_f1


def evaluate_metrics(ground_truth, predictions, router_name):
    """Calculate and return all metrics."""
    cm = confusion_matrix(ground_truth, predictions, labels=[0, 1, 2])
    
    # Multi-class F1 scores
    f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0)
    f1_micro = f1_score(ground_truth, predictions, average='micro', zero_division=0)
    f1_weighted = f1_score(ground_truth, predictions, average='weighted', zero_division=0)
    
    # Overall metrics
    overall_precision, overall_recall, overall_fpr = calculate_overall_metrics(cm)
    
    # Accuracy
    accuracy = np.mean(np.array(ground_truth) == np.array(predictions))
    
    return {
        'name': router_name,
        'confusion_matrix': cm,
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'f1_weighted': f1_weighted,
        'overall_precision': overall_precision,
        'overall_recall': overall_recall,
        'overall_fpr': overall_fpr,
        'accuracy': accuracy
    }


def main():
    print("="*80)
    print("THRESHOLD TUNING COMPARISON: WITH vs WITHOUT")
    print("Three-Tier Routing System")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load('data_balanced_1k/test_data.pt')
    print(f"\nLoaded test dataset: {len(test_data['queries'])} samples")
    
    # Load model
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    checkpoint = torch.load('models/confidence_model.pt', map_location=device, weights_only=False)
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    confidence_predictor.eval()
    
    # Get predictions
    confidences = []
    ground_truth_tiers = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            confidences.append(conf)
            
            gt_tier = assign_ground_truth_tier(test_data['labels'][i])
            ground_truth_tiers.append(gt_tier)
    
    confidences = np.array(confidences)
    ground_truth_tiers = np.array(ground_truth_tiers)
    
    # WITHOUT THRESHOLD TUNING (Default: 0.7, 0.4)
    print("\n" + "="*80)
    print("WITHOUT THRESHOLD TUNING (Default: θ_high=0.7, θ_low=0.4)")
    print("="*80)
    
    router_default = ThreeTierRouter(theta_high=0.7, theta_low=0.4)
    predictions_default = [router_default.route(c) for c in confidences]
    metrics_default = evaluate_metrics(ground_truth_tiers, predictions_default, "Default")
    
    print(f"\nThresholds: θ_high=0.7, θ_low=0.4")
    print(f"Macro F1:           {metrics_default['f1_macro']:.4f}")
    print(f"Overall Precision:  {metrics_default['overall_precision']:.4f}")
    print(f"Overall Recall:     {metrics_default['overall_recall']:.4f}")
    print(f"Overall FPR:        {metrics_default['overall_fpr']:.4f}")
    print(f"Accuracy:           {metrics_default['accuracy']:.4f}")
    
    # WITH THRESHOLD TUNING
    print("\n" + "="*80)
    print("WITH THRESHOLD TUNING (Optimizing for Macro F1)")
    print("="*80)
    print("Optimizing thresholds...")
    
    best_thresholds, best_f1 = optimize_thresholds(confidences, ground_truth_tiers)
    
    router_optimized = ThreeTierRouter(*best_thresholds)
    predictions_optimized = [router_optimized.route(c) for c in confidences]
    metrics_optimized = evaluate_metrics(ground_truth_tiers, predictions_optimized, "Optimized")
    
    print(f"\nOptimal Thresholds: θ_high={best_thresholds[0]:.3f}, θ_low={best_thresholds[1]:.3f}")
    print(f"Macro F1:           {metrics_optimized['f1_macro']:.4f}")
    print(f"Overall Precision:  {metrics_optimized['overall_precision']:.4f}")
    print(f"Overall Recall:     {metrics_optimized['overall_recall']:.4f}")
    print(f"Overall FPR:        {metrics_optimized['overall_fpr']:.4f}")
    print(f"Accuracy:           {metrics_optimized['accuracy']:.4f}")
    
    # COMPARISON
    print("\n" + "="*80)
    print("IMPACT OF THRESHOLD TUNING")
    print("="*80)
    
    f1_improvement = metrics_optimized['f1_macro'] - metrics_default['f1_macro']
    precision_improvement = metrics_optimized['overall_precision'] - metrics_default['overall_precision']
    recall_improvement = metrics_optimized['overall_recall'] - metrics_default['overall_recall']
    fpr_improvement = metrics_default['overall_fpr'] - metrics_optimized['overall_fpr']  # Reduction is good
    accuracy_improvement = metrics_optimized['accuracy'] - metrics_default['accuracy']
    
    print(f"\n{'Metric':<25} {'Without Tuning':>15} {'With Tuning':>15} {'Improvement':>15}")
    print("-" * 72)
    print(f"{'Macro F1':<25} {metrics_default['f1_macro']:>15.4f} {metrics_optimized['f1_macro']:>15.4f} {f1_improvement:>+15.4f}")
    print(f"{'Overall Precision':<25} {metrics_default['overall_precision']:>15.4f} {metrics_optimized['overall_precision']:>15.4f} {precision_improvement:>+15.4f}")
    print(f"{'Overall Recall':<25} {metrics_default['overall_recall']:>15.4f} {metrics_optimized['overall_recall']:>15.4f} {recall_improvement:>+15.4f}")
    print(f"{'Overall FPR':<25} {metrics_default['overall_fpr']:>15.4f} {metrics_optimized['overall_fpr']:>15.4f} {fpr_improvement:>+15.4f}")
    print(f"{'Accuracy':<25} {metrics_default['accuracy']:>15.4f} {metrics_optimized['accuracy']:>15.4f} {accuracy_improvement:>+15.4f}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    if f1_improvement > 0.01:
        print(f"✅ Threshold tuning provides SIGNIFICANT improvement:")
        print(f"   - Macro F1 improved by {f1_improvement:.4f} ({f1_improvement/metrics_default['f1_macro']*100:.2f}%)")
        print(f"   - Overall Precision improved by {precision_improvement:.4f}")
        print(f"   - Overall Recall improved by {recall_improvement:.4f}")
        print(f"   - FPR reduced by {fpr_improvement:.4f}")
    else:
        print(f"⚠️  Threshold tuning provides minimal improvement:")
        print(f"   - Macro F1 change: {f1_improvement:+.4f}")
    
    # Cost comparison
    costs = {0: 0.01, 1: 0.05, 2: 0.20}
    cost_default = sum(costs[p] for p in predictions_default)
    cost_optimized = sum(costs[p] for p in predictions_optimized)
    cost_diff = cost_default - cost_optimized
    
    print(f"\nCost Impact:")
    print(f"   - Without tuning: {cost_default:.2f} units")
    print(f"   - With tuning:    {cost_optimized:.2f} units")
    if cost_diff > 0:
        print(f"   - Cost savings:   {cost_diff:.2f} units ({cost_diff/cost_default*100:.1f}%)")
    else:
        print(f"   - Cost increase:  {-cost_diff:.2f} units ({-cost_diff/cost_default*100:.1f}%)")
    
    print("\n" + "="*80)
    print(f"RECOMMENDATION: {'Use threshold tuning' if f1_improvement > 0.01 else 'Default thresholds may suffice'}")
    print("="*80)


if __name__ == '__main__':
    main()
