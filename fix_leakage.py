"""
Fix data leakage by removing duplicates and creating proper train/test split
"""
import torch
import random
import os

def deduplicate_and_resplit():
    print("="*80)
    print("FIXING DATA LEAKAGE - DEDUPLICATION & PROPER SPLIT")
    print("="*80)
    
    # Load original combined data
    train_path = 'data_3k/training_data.pt'
    test_path = 'data_3k/test_data.pt'
    
    train_data = torch.load(train_path)
    test_data = torch.load(test_path)
    
    # Combine all data
    all_queries = train_data['queries'] + test_data['queries']
    all_hidden = train_data['hidden_states'] + test_data['hidden_states']
    all_ref_emb = train_data['reference_embeddings'] + test_data['reference_embeddings']
    all_labels = train_data['labels'] + test_data['labels']
    
    print(f"\nOriginal total: {len(all_queries)} examples")
    
    # Deduplicate based on lowercased, stripped queries
    seen = {}
    unique_indices = []
    
    for i, query in enumerate(all_queries):
        key = query.lower().strip()
        if key not in seen:
            seen[key] = i
            unique_indices.append(i)
    
    print(f"After deduplication: {len(unique_indices)} examples")
    print(f"Removed: {len(all_queries) - len(unique_indices)} duplicates")
    
    # Create deduplicated dataset
    dedup_queries = [all_queries[i] for i in unique_indices]
    dedup_hidden = [all_hidden[i] for i in unique_indices]
    dedup_ref_emb = [all_ref_emb[i] for i in unique_indices]
    dedup_labels = [all_labels[i] for i in unique_indices]
    
    # Stratified split on deduplicated data
    print("\nCreating stratified train/test split (80/20)...")
    random.seed(42)
    
    # Separate by label
    high_idx = [i for i, l in enumerate(dedup_labels) if l > 0.8]
    medium_idx = [i for i, l in enumerate(dedup_labels) if 0.3 <= l <= 0.8]
    low_idx = [i for i, l in enumerate(dedup_labels) if l < 0.3]
    
    print(f"\nLabel distribution:")
    print(f"  High confidence (>0.8):   {len(high_idx)}")
    print(f"  Medium confidence (0.3-0.8): {len(medium_idx)}")
    print(f"  Low confidence (<0.3):    {len(low_idx)}")
    
    # Shuffle each class
    random.shuffle(high_idx)
    random.shuffle(medium_idx)
    random.shuffle(low_idx)
    
    # 80/20 split for each class
    n_high_test = int(len(high_idx) * 0.2)
    n_medium_test = int(len(medium_idx) * 0.2)
    n_low_test = int(len(low_idx) * 0.2)
    
    test_indices = (
        high_idx[:n_high_test] +
        medium_idx[:n_medium_test] +
        low_idx[:n_low_test]
    )
    
    train_indices = (
        high_idx[n_high_test:] +
        medium_idx[n_medium_test:] +
        low_idx[n_low_test:]
    )
    
    # Create new datasets
    train_new = {
        'queries': [dedup_queries[i] for i in train_indices],
        'hidden_states': [dedup_hidden[i] for i in train_indices],
        'reference_embeddings': [dedup_ref_emb[i] for i in train_indices],
        'labels': [dedup_labels[i] for i in train_indices]
    }
    
    test_new = {
        'queries': [dedup_queries[i] for i in test_indices],
        'hidden_states': [dedup_hidden[i] for i in test_indices],
        'reference_embeddings': [dedup_ref_emb[i] for i in test_indices],
        'labels': [dedup_labels[i] for i in test_indices]
    }
    
    print(f"\nNew dataset sizes:")
    print(f"  Training: {len(train_new['queries'])} examples")
    print(f"  Test: {len(test_new['queries'])} examples")
    
    # Verify no overlap
    train_set = set(q.lower().strip() for q in train_new['queries'])
    test_set = set(q.lower().strip() for q in test_new['queries'])
    overlap = train_set.intersection(test_set)
    
    print(f"\nVerification:")
    print(f"  Overlap between train and test: {len(overlap)}")
    if len(overlap) == 0:
        print("  ✓ No leakage detected!")
    else:
        print(f"  ✗ Still {len(overlap)} duplicates!")
        return
    
    # Save to new location
    output_dir = 'data_3k_fixed'
    os.makedirs(output_dir, exist_ok=True)
    
    torch.save(train_new, f'{output_dir}/training_data.pt')
    torch.save(test_new, f'{output_dir}/test_data.pt')
    
    print(f"\n✓ Saved fixed datasets to '{output_dir}/'")
    print("="*80)

if __name__ == "__main__":
    deduplicate_and_resplit()
