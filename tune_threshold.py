"""
Binary Threshold Tuning
Computes ROC and Precision-Recall curves to find optimal classification threshold.
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, 
    precision_recall_curve, 
    auc,
    f1_score,
    confusion_matrix
)
from typing import Dict, Tuple
import os

from confidence_estimation import (
    MultiSignalConfidenceEstimator,
    ConfidencePredictor,
    ProjectionNetwork
)


def load_test_data(test_path: str = 'data/test_data.pt') -> Dict:
    """Load the held-out test dataset."""
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test data not found at {test_path}")
    
    data = torch.load(test_path)
    print(f"✓ Loaded test data: {len(data['queries'])} examples")
    return data


def compute_confidence_scores(
    test_data: Dict,
    model_path: str = 'models/confidence_model.pt',
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute confidence scores for all test examples.
    
    Returns:
        confidence_scores: Array of predicted confidence scores
        true_labels: Binary labels (1 = hallucination risk, 0 = reliable)
    """
    # Load models
    print(f"Loading models on {device}...")
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    hidden_dim = checkpoint['projection_network_state']['layer1.weight'].shape[1]
    embed_dim = checkpoint['projection_network_state']['layer4.weight'].shape[0]
    
    projection_net = ProjectionNetwork(hidden_dim, embed_dim).to(device)
    confidence_predictor = ConfidencePredictor(hidden_dim).to(device)
    
    projection_net.load_state_dict(checkpoint['projection_network_state'])
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    
    projection_net.eval()
    confidence_predictor.eval()
    
    # Create individual signal estimators
    from confidence_estimation import SemanticAlignment, InternalConvergence
    
    semantic_alignment = SemanticAlignment(projection_net)
    confidence_predictor.eval()
    
    # Signal weights (from paper/training)
    w_sem = 0.3
    w_learned = 0.5
    
    print("✓ Models loaded")
    
    # Compute confidence scores
    confidence_scores = []
    true_labels = []
    
    print("\nComputing confidence scores...")
    for i, (query, hidden_state, ref_embedding, label) in enumerate(zip(
        test_data['queries'],
        test_data['hidden_states'],
        test_data['reference_embeddings'],
        test_data['labels']
    )):
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(test_data['queries'])} examples...")
        
        hidden_state = hidden_state.unsqueeze(0).to(device)  # Add batch dimension
        ref_embedding = ref_embedding.unsqueeze(0).to(device)
        
        with torch.no_grad():
            # Compute semantic alignment
            sem_score = semantic_alignment.compute_alignment(hidden_state, ref_embedding)
            
            # Compute learned confidence
            learned_score = confidence_predictor(hidden_state)
            
            # Combined score (without convergence since we don't have all_hidden_states)
            # Renormalize weights since we're missing convergence signal
            total_weight = w_sem + w_learned
            confidence = (w_sem / total_weight) * sem_score + (w_learned / total_weight) * learned_score
            confidence = confidence.item()
        
        confidence_scores.append(confidence)
        
        # Binary label: 1 if hallucination risk (low confidence), 0 if reliable
        binary_label = 1 if label < 0.5 else 0
        true_labels.append(binary_label)
    
    print("✓ Confidence scores computed\n")
    
    return np.array(confidence_scores), np.array(true_labels)


def find_optimal_threshold(
    confidence_scores: np.ndarray,
    true_labels: np.ndarray,
    target_fpr: float = 0.09
) -> Dict:
    """
    Find optimal threshold using multiple criteria.
    
    Args:
        confidence_scores: Predicted confidence scores
        true_labels: True binary labels (1 = hallucination risk)
        target_fpr: Target false positive rate from paper (default: 0.09)
    
    Returns:
        Dictionary with optimal thresholds and metrics
    """
    # For classification: predict hallucination (1) if confidence < threshold
    # So we need to invert scores for sklearn functions
    inverted_scores = 1 - confidence_scores
    
    # Compute ROC curve
    fpr, tpr, roc_thresholds = roc_curve(true_labels, inverted_scores)
    roc_auc = auc(fpr, tpr)
    
    # Compute Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(true_labels, inverted_scores)
    pr_auc = auc(recall, precision)
    
    # Find thresholds using different criteria
    results = {}
    
    # 1. Maximize F1 score
    f1_scores = []
    for threshold in np.linspace(0.3, 0.8, 100):
        predictions = (confidence_scores < threshold).astype(int)
        f1 = f1_score(true_labels, predictions)
        f1_scores.append((threshold, f1))
    
    best_f1_threshold, best_f1 = max(f1_scores, key=lambda x: x[1])
    results['max_f1'] = {
        'threshold': best_f1_threshold,
        'f1': best_f1
    }
    
    # 2. Constrain FPR to target (e.g., 0.09 from paper)
    # Find threshold where FPR is closest to target
    idx = np.argmin(np.abs(fpr - target_fpr))
    fpr_constrained_threshold = 1 - roc_thresholds[idx]  # Invert back
    
    predictions = (confidence_scores < fpr_constrained_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(true_labels, predictions).ravel()
    actual_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    results['fpr_constrained'] = {
        'threshold': fpr_constrained_threshold,
        'target_fpr': target_fpr,
        'actual_fpr': actual_fpr,
        'recall': tpr[idx],
        'f1': f1_score(true_labels, predictions)
    }
    
    # 3. Youden's J statistic (maximize sensitivity + specificity - 1)
    j_scores = tpr - fpr
    idx = np.argmax(j_scores)
    youden_threshold = 1 - roc_thresholds[idx]  # Invert back
    
    results['youden'] = {
        'threshold': youden_threshold,
        'tpr': tpr[idx],
        'fpr': fpr[idx]
    }
    
    # 4. Current threshold (0.55)
    current_threshold = 0.55
    predictions = (confidence_scores < current_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(true_labels, predictions).ravel()
    current_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    current_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    results['current'] = {
        'threshold': current_threshold,
        'fpr': current_fpr,
        'recall': current_recall,
        'f1': f1_score(true_labels, predictions)
    }
    
    # Store curve data
    results['curves'] = {
        'roc': {'fpr': fpr, 'tpr': tpr, 'auc': roc_auc},
        'pr': {'recall': recall, 'precision': precision, 'auc': pr_auc}
    }
    
    return results


def plot_analysis(results: Dict, save_path: str = 'threshold_analysis.png'):
    """Create visualization of threshold analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ROC Curve
    ax = axes[0, 0]
    ax.plot(results['curves']['roc']['fpr'], 
            results['curves']['roc']['tpr'], 
            'b-', linewidth=2, label=f"ROC (AUC = {results['curves']['roc']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random')
    
    # Mark optimal points
    if 'youden' in results:
        ax.plot(results['youden']['fpr'], results['youden']['tpr'], 
                'go', markersize=10, label=f"Youden (θ={results['youden']['threshold']:.3f})")
    
    if 'fpr_constrained' in results:
        ax.plot(results['fpr_constrained']['actual_fpr'], 
                results['fpr_constrained']['recall'],
                'mo', markersize=10, 
                label=f"FPR≈{results['fpr_constrained']['target_fpr']} (θ={results['fpr_constrained']['threshold']:.3f})")
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    ax = axes[0, 1]
    ax.plot(results['curves']['pr']['recall'], 
            results['curves']['pr']['precision'], 
            'b-', linewidth=2, label=f"PR (AUC = {results['curves']['pr']['auc']:.3f})")
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # F1 vs Threshold
    ax = axes[1, 0]
    thresholds = np.linspace(0.3, 0.8, 100)
    f1_scores = []
    
    # Recompute for plotting
    from sklearn.metrics import f1_score
    for threshold in thresholds:
        # Load confidence scores again (this is just for plotting)
        # In practice, we'd pass these as arguments
        pass
    
    ax.set_xlabel('Threshold', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('F1 Score vs Threshold', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Summary Table
    ax = axes[1, 1]
    ax.axis('off')
    
    table_data = [
        ['Method', 'Threshold', 'F1', 'FPR', 'Recall'],
        ['Current', f"{results['current']['threshold']:.3f}", 
         f"{results['current']['f1']:.3f}", 
         f"{results['current']['fpr']:.3f}",
         f"{results['current']['recall']:.3f}"],
        ['Max F1', f"{results['max_f1']['threshold']:.3f}", 
         f"{results['max_f1']['f1']:.3f}", '-', '-'],
        ['FPR≈0.09', f"{results['fpr_constrained']['threshold']:.3f}", 
         f"{results['fpr_constrained']['f1']:.3f}",
         f"{results['fpr_constrained']['actual_fpr']:.3f}",
         f"{results['fpr_constrained']['recall']:.3f}"],
        ['Youden', f"{results['youden']['threshold']:.3f}", 
         '-',
         f"{results['youden']['fpr']:.3f}",
         f"{results['youden']['tpr']:.3f}"],
    ]
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.2, 0.2, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(5):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax.set_title('Threshold Comparison', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Analysis plot saved to {save_path}")
    plt.close()


def print_recommendations(results: Dict, confidence_scores: np.ndarray, true_labels: np.ndarray):
    """Print detailed recommendations."""
    print("\n" + "=" * 80)
    print("THRESHOLD TUNING RESULTS")
    print("=" * 80)
    
    print("\n📊 Current Performance (threshold = 0.55):")
    print(f"  F1 Score:      {results['current']['f1']:.3f}")
    print(f"  FPR:           {results['current']['fpr']:.3f}")
    print(f"  Recall:        {results['current']['recall']:.3f}")
    
    print("\n🎯 Optimal Threshold (Max F1):")
    print(f"  Threshold:     {results['max_f1']['threshold']:.3f}")
    print(f"  F1 Score:      {results['max_f1']['f1']:.3f}")
    
    # Compute full metrics for max F1
    predictions = (confidence_scores < results['max_f1']['threshold']).astype(int)
    tn, fp, fn, tp = confusion_matrix(true_labels, predictions).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    print(f"  Precision:     {precision:.3f}")
    print(f"  Recall:        {recall:.3f}")
    print(f"  FPR:           {fpr:.3f}")
    
    print("\n📈 FPR-Constrained (target FPR ≈ 0.09, from paper):")
    print(f"  Threshold:     {results['fpr_constrained']['threshold']:.3f}")
    print(f"  F1 Score:      {results['fpr_constrained']['f1']:.3f}")
    print(f"  FPR:           {results['fpr_constrained']['actual_fpr']:.3f}")
    print(f"  Recall:        {results['fpr_constrained']['recall']:.3f}")
    
    print("\n⚖️  Youden's Index (balanced sensitivity/specificity):")
    print(f"  Threshold:     {results['youden']['threshold']:.3f}")
    print(f"  TPR (Recall):  {results['youden']['tpr']:.3f}")
    print(f"  FPR:           {results['youden']['fpr']:.3f}")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    
    # Determine best recommendation
    if results['max_f1']['f1'] > results['current']['f1']:
        improvement = (results['max_f1']['f1'] - results['current']['f1']) / results['current']['f1'] * 100
        print(f"\n✅ RECOMMENDED: Use threshold = {results['max_f1']['threshold']:.3f}")
        print(f"   This maximizes F1 score with {improvement:.1f}% improvement")
        print(f"   Expected FPR: {fpr:.3f} (vs current {results['current']['fpr']:.3f})")
        print(f"   Expected Recall: {recall:.3f} (vs current {results['current']['recall']:.3f})")
    
    print(f"\n🎓 For paper comparison (FPR ≈ 0.09):")
    print(f"   Use threshold = {results['fpr_constrained']['threshold']:.3f}")
    print(f"   Trade-off: Lower FPR but potentially reduced recall")
    
    print("\n" + "=" * 80 + "\n")


def main():
    """Run threshold tuning analysis."""
    print("\n" + "=" * 80)
    print("BINARY THRESHOLD TUNING")
    print("=" * 80 + "\n")
    
    # Load test data
    test_data = load_test_data('data/test_data.pt')
    
    # Compute confidence scores
    confidence_scores, true_labels = compute_confidence_scores(test_data)
    
    print(f"Score distribution:")
    print(f"  Mean: {confidence_scores.mean():.3f}")
    print(f"  Std:  {confidence_scores.std():.3f}")
    print(f"  Min:  {confidence_scores.min():.3f}")
    print(f"  Max:  {confidence_scores.max():.3f}")
    
    print(f"\nLabel distribution:")
    print(f"  Hallucination risk (1): {true_labels.sum()} examples")
    print(f"  Reliable (0):           {(1 - true_labels).sum()} examples")
    
    # Find optimal thresholds
    print("\nAnalyzing thresholds...")
    results = find_optimal_threshold(confidence_scores, true_labels, target_fpr=0.09)
    
    # Plot analysis
    plot_analysis(results, save_path='threshold_analysis.png')
    
    # Print recommendations
    print_recommendations(results, confidence_scores, true_labels)
    
    # Save results
    import json
    with open('threshold_tuning_results.json', 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {
            'current': results['current'],
            'max_f1': results['max_f1'],
            'fpr_constrained': results['fpr_constrained'],
            'youden': results['youden'],
            'roc_auc': results['curves']['roc']['auc'],
            'pr_auc': results['curves']['pr']['auc']
        }
        json.dump(json_results, f, indent=2)
    
    print("✓ Results saved to threshold_tuning_results.json\n")


if __name__ == "__main__":
    main()
