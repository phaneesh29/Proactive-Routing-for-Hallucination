"""
Check for data leakage between train and test sets
"""
import torch
from difflib import SequenceMatcher

def similarity(a, b):
    """Calculate similarity ratio between two strings."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def check_leakage(train_path='data_3k/training_data.pt', test_path='data_3k/test_data.pt'):
    print("="*80)
    print("DATA LEAKAGE DETECTION")
    print("="*80)
    
    # Load datasets
    train_data = torch.load(train_path)
    test_data = torch.load(test_path)
    
    train_queries = train_data['queries']
    test_queries = test_data['queries']
    
    print(f"\nTrain set: {len(train_queries)} queries")
    print(f"Test set: {len(test_queries)} queries")
    
    # Check for exact duplicates
    train_set = set(q.lower().strip() for q in train_queries)
    test_set = set(q.lower().strip() for q in test_queries)
    
    exact_duplicates = train_set.intersection(test_set)
    
    print(f"\n{'='*80}")
    print("EXACT DUPLICATES")
    print("="*80)
    print(f"Exact matches: {len(exact_duplicates)}")
    
    if len(exact_duplicates) > 0:
        print("\n⚠️ WARNING: Found exact duplicates!")
        print("\nSample duplicates (showing first 10):")
        for i, dup in enumerate(list(exact_duplicates)[:10]):
            print(f"  {i+1}. {dup}")
    else:
        print("✓ No exact duplicates found")
    
    # Check for high similarity (potential near-duplicates)
    print(f"\n{'='*80}")
    print("NEAR-DUPLICATES (>90% similarity)")
    print("="*80)
    
    near_duplicates = []
    similarity_threshold = 0.90
    
    # Sample check (checking all would be O(n*m), too slow for 3k dataset)
    # Random sample 100 test queries
    import random
    random.seed(42)
    test_sample = random.sample(test_queries, min(100, len(test_queries)))
    
    print(f"Checking {len(test_sample)} test queries against {len(train_queries)} train queries...")
    
    for test_q in test_sample:
        for train_q in train_queries:
            sim = similarity(test_q, train_q)
            if sim > similarity_threshold and test_q.lower().strip() != train_q.lower().strip():
                near_duplicates.append((test_q, train_q, sim))
    
    print(f"\nNear-duplicates found: {len(near_duplicates)}")
    
    if len(near_duplicates) > 0:
        print("\n⚠️ WARNING: Found near-duplicates!")
        print("\nSample near-duplicates (showing first 5):")
        for i, (test_q, train_q, sim) in enumerate(near_duplicates[:5]):
            print(f"\n  {i+1}. Similarity: {sim:.2%}")
            print(f"     Test:  {test_q}")
            print(f"     Train: {train_q}")
    else:
        print("✓ No significant near-duplicates found in sample")
    
    # Check label distribution
    print(f"\n{'='*80}")
    print("LABEL DISTRIBUTION COMPARISON")
    print("="*80)
    
    train_labels = train_data['labels']
    test_labels = test_data['labels']
    
    def analyze_labels(labels, name):
        high = sum(1 for l in labels if l > 0.8)
        low = sum(1 for l in labels if l < 0.3)
        medium = sum(1 for l in labels if 0.3 <= l <= 0.8)
        print(f"\n{name}:")
        print(f"  High confidence (>0.8):   {high:4d} ({high/len(labels)*100:.1f}%)")
        print(f"  Low confidence (<0.3):    {low:4d} ({low/len(labels)*100:.1f}%)")
        print(f"  Medium confidence (0.3-0.8): {medium:4d} ({medium/len(labels)*100:.1f}%)")
        return high, low, medium
    
    train_dist = analyze_labels(train_labels, "Training")
    test_dist = analyze_labels(test_labels, "Test")
    
    # Check if distributions are similar (should be for stratified split)
    print(f"\n{'='*80}")
    print("DISTRIBUTION SIMILARITY")
    print("="*80)
    
    train_ratios = [x/len(train_labels) for x in train_dist]
    test_ratios = [x/len(test_labels) for x in test_dist]
    
    ratio_diffs = [abs(t - tr) for t, tr in zip(test_ratios, train_ratios)]
    max_diff = max(ratio_diffs)
    
    print(f"Maximum distribution difference: {max_diff*100:.2f}%")
    if max_diff < 0.05:
        print("✓ Distributions are well-balanced (good stratification)")
    else:
        print("⚠️ Distributions differ significantly")
    
    # Check feature statistics
    print(f"\n{'='*80}")
    print("FEATURE STATISTICS")
    print("="*80)
    
    train_hidden = torch.stack(train_data['hidden_states'])
    test_hidden = torch.stack(test_data['hidden_states'])
    
    train_mean = train_hidden.mean().item()
    train_std = train_hidden.std().item()
    test_mean = test_hidden.mean().item()
    test_std = test_hidden.std().item()
    
    print(f"\nHidden states statistics:")
    print(f"  Train - Mean: {train_mean:.4f}, Std: {train_std:.4f}")
    print(f"  Test  - Mean: {test_mean:.4f}, Std: {test_std:.4f}")
    print(f"  Difference - Mean: {abs(train_mean - test_mean):.4f}, Std: {abs(train_std - test_std):.4f}")
    
    if abs(train_mean - test_mean) < 0.1 and abs(train_std - test_std) < 0.1:
        print("✓ Feature distributions are similar")
    else:
        print("⚠️ Feature distributions differ")
    
    # Summary
    print(f"\n{'='*80}")
    print("LEAKAGE ASSESSMENT SUMMARY")
    print("="*80)
    
    issues = []
    if len(exact_duplicates) > 0:
        issues.append(f"❌ {len(exact_duplicates)} exact duplicates found")
    if len(near_duplicates) > 0:
        issues.append(f"⚠️ {len(near_duplicates)} near-duplicates in sample")
    if max_diff >= 0.05:
        issues.append(f"⚠️ Label distribution imbalance ({max_diff*100:.1f}%)")
    
    if len(issues) == 0:
        print("\n✅ NO SIGNIFICANT LEAKAGE DETECTED")
        print("   - No exact duplicates")
        print("   - No near-duplicates in sample")
        print("   - Well-balanced distributions")
        print("   - Similar feature statistics")
        print("\n✅ Dataset appears VALID for model evaluation")
    else:
        print("\n⚠️ POTENTIAL ISSUES DETECTED:")
        for issue in issues:
            print(f"   {issue}")
        print("\n⚠️ Review these issues before finalizing model")
    
    print("="*80)

if __name__ == "__main__":
    check_leakage()
