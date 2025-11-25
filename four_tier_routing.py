"""
Three-Tier Routing System with Multi-Class F1 Score
Routes queries to: Local → RAG → Large Model
Based on confidence intervals
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from confidence_estimation import ConfidencePredictor


class ThreeTierRouter:
    """
    Routes queries to three different processing tiers based on confidence.
    
    Routing Logic:
    - Tier 0 (Local): confidence >= θ_high (e.g., 0.7) - Handle locally
    - Tier 1 (RAG): θ_low <= confidence < θ_high (e.g., 0.4-0.7) - Use retrieval
    - Tier 2 (Large Model): confidence < θ_low (e.g., <0.4) - Escalate to GPT-4
    """
    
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
    """
    Assign ground truth tier based on response quality.
    
    Label interpretation (from your dataset):
    - label < 0.3: Hallucination → needs Large Model (Tier 2)
    - 0.3 <= label < 0.7: Medium quality → can use RAG (Tier 1)
    - label >= 0.7: High quality → can handle Local (Tier 0)
    """
    if label < 0.3:
        return 2  # Large Model
    elif label < 0.7:
        return 1  # RAG
    else:
        return 0  # Local


def optimize_thresholds(confidences, ground_truth_tiers):
    """
    Find optimal thresholds for 3-tier routing.
    Uses grid search to maximize macro F1 score.
    """
    best_f1 = 0
    best_thresholds = (0.7, 0.4)
    
    # Grid search over possible threshold combinations
    for theta_high in np.linspace(0.5, 0.9, 30):
        for theta_low in np.linspace(0.1, theta_high - 0.1, 30):
            router = ThreeTierRouter(theta_high, theta_low)
            predictions = [router.route(c) for c in confidences]
            
            # Calculate macro F1
            f1_macro = f1_score(ground_truth_tiers, predictions, average='macro', zero_division=0)
            
            if f1_macro > best_f1:
                best_f1 = f1_macro
                best_thresholds = (theta_high, theta_low)
    
    return best_thresholds, best_f1


def evaluate_three_tier_routing(test_data_path='data_balanced_1k/test_data.pt', 
                                model_path='models/confidence_model.pt'):
    """
    Evaluate 3-tier routing system with multi-class F1 scores.
    """
    print("="*80)
    print("THREE-TIER ROUTING EVALUATION WITH MULTI-CLASS F1")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load(test_data_path)
    print(f"\nLoaded test dataset: {len(test_data['queries'])} samples")
    
    # Load model
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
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
            
            # Assign ground truth tier based on label quality
            gt_tier = assign_ground_truth_tier(test_data['labels'][i])
            ground_truth_tiers.append(gt_tier)
    
    confidences = np.array(confidences)
    ground_truth_tiers = np.array(ground_truth_tiers)
    
    # Distribution of ground truth tiers
    print("\nGround Truth Distribution:")
    for tier in range(3):
        count = np.sum(ground_truth_tiers == tier)
        tier_name = ThreeTierRouter().get_tier_name(tier)
        print(f"  Tier {tier} ({tier_name}): {count} ({count/len(ground_truth_tiers)*100:.1f}%)")
    
    # Evaluate with default thresholds
    print("\n" + "="*80)
    print("DEFAULT THRESHOLDS (θ_high=0.7, θ_low=0.4)")
    print("="*80)
    
    router_default = ThreeTierRouter(theta_high=0.7, theta_low=0.4)
    predictions_default = [router_default.route(c) for c in confidences]
    
    evaluate_routing(ground_truth_tiers, predictions_default, router_default)
    
    # Optimize thresholds
    print("\n" + "="*80)
    print("OPTIMIZING THRESHOLDS (Grid Search)")
    print("="*80)
    print("This may take a few moments...")
    
    best_thresholds, best_f1 = optimize_thresholds(confidences, ground_truth_tiers)
    print(f"\nOptimal Thresholds Found:")
    print(f"  θ_high = {best_thresholds[0]:.3f}")
    print(f"  θ_low  = {best_thresholds[1]:.3f}")
    print(f"  Macro F1 = {best_f1:.4f}")
    
    # Evaluate with optimized thresholds
    print("\n" + "="*80)
    print(f"OPTIMIZED THRESHOLDS (θ_high={best_thresholds[0]:.3f}, θ_low={best_thresholds[1]:.3f})")
    print("="*80)
    
    router_optimized = ThreeTierRouter(*best_thresholds)
    predictions_optimized = [router_optimized.route(c) for c in confidences]
    
    evaluate_routing(ground_truth_tiers, predictions_optimized, router_optimized)
    
    # Cost analysis
    print("\n" + "="*80)
    print("COST ANALYSIS")
    print("="*80)
    
    analyze_costs(predictions_default, predictions_optimized, len(ground_truth_tiers))


def evaluate_routing(ground_truth, predictions, router):
    """Evaluate routing performance with detailed metrics."""
    
    # Confusion Matrix
    cm = confusion_matrix(ground_truth, predictions, labels=[0, 1, 2])
    
    print("\nConfusion Matrix:")
    print("Rows: Actual | Columns: Predicted")
    print(f"{'':12} {'Local':>8} {'RAG':>8} {'Large':>8}")
    tier_names = ["Local", "RAG", "Large"]
    for i, name in enumerate(tier_names):
        print(f"{name:12} {cm[i,0]:8d} {cm[i,1]:8d} {cm[i,2]:8d}")
    
    # Classification Report
    print("\nPer-Class Metrics:")
    print(classification_report(ground_truth, predictions, 
                                target_names=tier_names,
                                labels=[0, 1, 2],
                                zero_division=0))
    
    # Multi-class F1 scores
    f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0)
    f1_micro = f1_score(ground_truth, predictions, average='micro', zero_division=0)
    f1_weighted = f1_score(ground_truth, predictions, average='weighted', zero_division=0)
    
    print("Multi-Class F1 Scores:")
    print(f"  Macro F1:    {f1_macro:.4f} (unweighted average across classes)")
    print(f"  Micro F1:    {f1_micro:.4f} (aggregate TP/FP/FN)")
    print(f"  Weighted F1: {f1_weighted:.4f} (support-weighted average)")
    
    # Per-class Precision, Recall, FPR
    print("\nPer-Class Precision, Recall, and False Positive Rate:")
    print(f"{'Tier':<12} {'Precision':>10} {'Recall':>10} {'FPR':>10}")
    print("-" * 45)
    
    for tier in range(3):
        tier_name = router.get_tier_name(tier)
        
        # Calculate per-class metrics
        tp = cm[tier, tier]
        fp = cm[:, tier].sum() - tp
        fn = cm[tier, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        print(f"{tier_name:<12} {precision:10.4f} {recall:10.4f} {fpr:10.4f}")
    
    # Routing distribution
    print("\nRouting Distribution:")
    for tier in range(3):
        count = np.sum(np.array(predictions) == tier)
        tier_name = router.get_tier_name(tier)
        print(f"  {tier_name:12}: {count:4d} ({count/len(predictions)*100:5.1f}%)")
    
    # Accuracy
    accuracy = np.mean(np.array(ground_truth) == np.array(predictions))
    print(f"\nOverall Accuracy: {accuracy:.4f}")
    
    # Overall metrics (macro-averaged across all tiers)
    print("\n" + "="*45)
    print("OVERALL ARCHITECTURE METRICS (Macro-Averaged)")
    print("="*45)
    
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
    
    print(f"Overall Precision: {overall_precision:.4f}")
    print(f"Overall Recall:    {overall_recall:.4f}")
    print(f"Overall FPR:       {overall_fpr:.4f}")
    print("="*45)


def analyze_costs(predictions_default, predictions_optimized, total_queries):
    """
    Analyze cost implications of routing decisions.
    
    Cost assumptions (relative units):
    - Local: 0.01 (very cheap)
    - RAG: 0.05 (cheap)
    - Large Model: 0.20 (expensive)
    """
    costs = {0: 0.01, 1: 0.05, 2: 0.20}
    
    # Calculate costs for each strategy
    cost_default = sum(costs[p] for p in predictions_default)
    cost_optimized = sum(costs[p] for p in predictions_optimized)
    cost_all_local = total_queries * costs[0]
    cost_all_large = total_queries * costs[2]
    
    print("\nCost Comparison (Relative Units):")
    print(f"  All Local:         {cost_all_local:8.2f} (baseline - risky)")
    print(f"  All Large Model:   {cost_all_large:8.2f} (baseline - safe)")
    print(f"  Default Routing:   {cost_default:8.2f}")
    print(f"  Optimized Routing: {cost_optimized:8.2f}")
    
    savings_vs_large = (cost_all_large - cost_optimized) / cost_all_large * 100
    print(f"\nSavings vs All-Large: {savings_vs_large:.1f}%")
    
    if cost_optimized < cost_default:
        savings = (cost_default - cost_optimized) / cost_default * 100
        print(f"Optimization Benefit: {savings:.1f}% cost reduction")
    else:
        increase = (cost_optimized - cost_default) / cost_default * 100
        print(f"Optimization Cost: {increase:.1f}% cost increase")


def main():
    evaluate_three_tier_routing()


if __name__ == '__main__':
    main()
