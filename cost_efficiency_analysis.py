"""
Cost Efficiency Analysis for Adaptive Routing
Computes cost savings from routing queries based on confidence thresholds
"""

import torch
import numpy as np
from confidence_estimation import ProjectionNetwork, ConfidencePredictor


def analyze_cost_efficiency(
    test_path='data/test_data.pt',
    model_path='models/confidence_model.pt',
    threshold=0.381,
    local_cost_per_1k=0.0,      # SmolLM2-360M (local) - essentially free
    cloud_cost_per_1k=2.0        # GPT-4 or similar cloud model
):
    """
    Analyze cost efficiency of adaptive routing strategy.
    
    Args:
        test_path: Path to test dataset
        model_path: Path to trained confidence model
        threshold: Confidence threshold for routing decisions
        local_cost_per_1k: Cost per 1000 tokens for local model (default: free)
        cloud_cost_per_1k: Cost per 1000 tokens for cloud model (default: $2)
    
    Returns:
        Dictionary with cost efficiency metrics
    """
    print("="*80)
    print("COST EFFICIENCY ANALYSIS")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load(test_path)
    n_queries = len(test_data['queries'])
    print(f"\nAnalyzing {n_queries} test queries")
    
    # Load model
    projection_net = ProjectionNetwork(input_dim=960, output_dim=384).to(device)
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    projection_net.load_state_dict(checkpoint['projection_network_state'])
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    
    projection_net.eval()
    confidence_predictor.eval()
    
    # Get predictions and routing decisions
    confidences = []
    ground_truth = []
    routing_decisions = []  # 0 = local, 1 = cloud
    
    with torch.no_grad():
        for i in range(n_queries):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            confidences.append(conf)
            
            # Ground truth: low confidence (< 0.3) = hallucination risk
            true_label = 1 if test_data['labels'][i] < 0.3 else 0
            ground_truth.append(true_label)
            
            # Routing decision: if confidence < threshold, route to cloud
            route_to_cloud = 1 if conf < threshold else 0
            routing_decisions.append(route_to_cloud)
    
    confidences = np.array(confidences)
    ground_truth = np.array(ground_truth)
    routing_decisions = np.array(routing_decisions)
    
    # Count routing decisions
    n_local = np.sum(routing_decisions == 0)
    n_cloud = np.sum(routing_decisions == 1)
    
    # Estimate average tokens per query (assuming ~100 tokens avg)
    avg_tokens_per_query = 100
    total_tokens = n_queries * avg_tokens_per_query
    
    # Calculate costs
    # Baseline: All queries to cloud
    baseline_cost = (total_tokens / 1000) * cloud_cost_per_1k
    
    # Adaptive routing: local for high confidence, cloud for low confidence
    local_tokens = n_local * avg_tokens_per_query
    cloud_tokens = n_cloud * avg_tokens_per_query
    
    adaptive_cost = (local_tokens / 1000) * local_cost_per_1k + \
                    (cloud_tokens / 1000) * cloud_cost_per_1k
    
    # Calculate savings
    cost_savings = baseline_cost - adaptive_cost
    cost_reduction_pct = (cost_savings / baseline_cost) * 100 if baseline_cost > 0 else 0
    
    # Calculate quality metrics
    # True positives: correctly routed hallucinations to cloud
    # False negatives: hallucinations sent to local (risky!)
    # True negatives: correctly kept reliable queries on local
    # False positives: reliable queries sent to cloud (wasteful but safe)
    
    tp = np.sum((ground_truth == 1) & (routing_decisions == 1))
    fn = np.sum((ground_truth == 1) & (routing_decisions == 0))
    tn = np.sum((ground_truth == 0) & (routing_decisions == 0))
    fp = np.sum((ground_truth == 0) & (routing_decisions == 1))
    
    hallucination_catch_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
    local_efficiency = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Print results
    print(f"\n{'ROUTING STATISTICS':-^80}")
    print(f"Total queries:              {n_queries}")
    print(f"Routed to LOCAL:            {n_local} ({n_local/n_queries*100:.1f}%)")
    print(f"Routed to CLOUD:            {n_cloud} ({n_cloud/n_queries*100:.1f}%)")
    print(f"Confidence threshold:       {threshold}")
    
    print(f"\n{'COST ANALYSIS':-^80}")
    print(f"Average tokens per query:   {avg_tokens_per_query}")
    print(f"Total tokens:               {total_tokens:,}")
    print(f"\nLocal model cost (per 1k):  ${local_cost_per_1k:.4f}")
    print(f"Cloud model cost (per 1k):  ${cloud_cost_per_1k:.4f}")
    
    print(f"\n{'BASELINE (All Cloud)':-^40}")
    print(f"  Total cost:               ${baseline_cost:.2f}")
    
    print(f"\n{'ADAPTIVE ROUTING':-^40}")
    print(f"  Local tokens:             {local_tokens:,} (${local_tokens/1000*local_cost_per_1k:.2f})")
    print(f"  Cloud tokens:             {cloud_tokens:,} (${cloud_tokens/1000*cloud_cost_per_1k:.2f})")
    print(f"  Total cost:               ${adaptive_cost:.2f}")
    
    print(f"\n{'SAVINGS':-^40}")
    print(f"  Cost reduction:           ${cost_savings:.2f}")
    print(f"  Percentage saved:         {cost_reduction_pct:.1f}%")
    
    print(f"\n{'QUALITY METRICS':-^80}")
    print(f"Hallucination catch rate:   {hallucination_catch_rate*100:.1f}% ({tp}/{tp+fn})")
    print(f"Local efficiency:           {local_efficiency*100:.1f}% ({tn}/{tn+fp})")
    print(f"\nConfusion Matrix (Routing):")
    print(f"  True Negatives (TN):      {tn} (safe on local)")
    print(f"  False Positives (FP):     {fp} (wasteful routing to cloud)")
    print(f"  False Negatives (FN):     {fn} (RISK: hallucination on local)")
    print(f"  True Positives (TP):      {tp} (hallucination caught)")
    
    print(f"\n{'RISK-COST TRADE-OFF':-^80}")
    risk_queries = fn  # Hallucinations that went to local
    risk_pct = (fn / n_queries) * 100 if n_queries > 0 else 0
    print(f"High-risk queries:          {risk_queries} ({risk_pct:.1f}% of total)")
    print(f"Cost per query saved:       ${cost_savings/n_queries:.4f}")
    
    if risk_queries > 0:
        cost_per_risk = cost_savings / risk_queries
        print(f"Cost saved per risky query: ${cost_per_risk:.2f}")
        print(f"\n⚠️  Warning: {risk_queries} potential hallucinations routed to local model")
    else:
        print(f"\n✅ Zero hallucinations routed to local - perfect safety!")
    
    print("="*80 + "\n")
    
    return {
        'n_queries': n_queries,
        'n_local': int(n_local),
        'n_cloud': int(n_cloud),
        'baseline_cost': float(baseline_cost),
        'adaptive_cost': float(adaptive_cost),
        'cost_savings': float(cost_savings),
        'cost_reduction_pct': float(cost_reduction_pct),
        'hallucination_catch_rate': float(hallucination_catch_rate),
        'local_efficiency': float(local_efficiency),
        'risk_queries': int(fn),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Cost Efficiency Analysis')
    parser.add_argument('--test_path', type=str, default='data/test_data.pt')
    parser.add_argument('--model_path', type=str, default='models/confidence_model.pt')
    parser.add_argument('--threshold', type=float, default=0.381,
                       help='Confidence threshold for routing')
    parser.add_argument('--local_cost', type=float, default=0.0,
                       help='Cost per 1k tokens for local model')
    parser.add_argument('--cloud_cost', type=float, default=2.0,
                       help='Cost per 1k tokens for cloud model (e.g., GPT-4)')
    
    args = parser.parse_args()
    
    results = analyze_cost_efficiency(
        args.test_path,
        args.model_path,
        args.threshold,
        args.local_cost,
        args.cloud_cost
    )
    
    # Save results
    import json
    with open('cost_efficiency_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Results saved to cost_efficiency_results.json")


if __name__ == "__main__":
    main()
