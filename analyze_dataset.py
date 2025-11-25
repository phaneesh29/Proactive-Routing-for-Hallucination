import torch

# Load datasets
train_data = torch.load('data/training_data.pt')
test_data = torch.load('data/test_data.pt')

print("=" * 70)
print("DATASET STRUCTURE SUMMARY")
print("=" * 70)

print(f"\nTraining Set: {len(train_data['queries'])} examples")
print(f"Test Set: {len(test_data['queries'])} examples")
print(f"Total: {len(train_data['queries']) + len(test_data['queries'])} examples")

# Analyze training labels
train_labels = train_data['labels']
high = sum(1 for l in train_labels if l > 0.8)
low = sum(1 for l in train_labels if l < 0.3)
medium = sum(1 for l in train_labels if 0.3 <= l <= 0.8)

print("\n" + "=" * 70)
print("TRAINING SET DISTRIBUTION")
print("=" * 70)
print(f"High Confidence (label > 0.8):   {high:4d} ({high/len(train_labels)*100:.1f}%)")
print(f"Low Confidence (label < 0.3):    {low:4d} ({low/len(train_labels)*100:.1f}%)")
print(f"Medium Confidence (0.3-0.8):     {medium:4d} ({medium/len(train_labels)*100:.1f}%)")

# Analyze test labels
test_labels = test_data['labels']
high_t = sum(1 for l in test_labels if l > 0.8)
low_t = sum(1 for l in test_labels if l < 0.3)
medium_t = sum(1 for l in test_labels if 0.3 <= l <= 0.8)

print("\n" + "=" * 70)
print("TEST SET DISTRIBUTION")
print("=" * 70)
print(f"High Confidence (label > 0.8):   {high_t:4d} ({high_t/len(test_labels)*100:.1f}%)")
print(f"Low Confidence (label < 0.3):    {low_t:4d} ({low_t/len(test_labels)*100:.1f}%)")
print(f"Medium Confidence (0.3-0.8):     {medium_t:4d} ({medium_t/len(test_labels)*100:.1f}%)")

print("\n" + "=" * 70)
print("DATASET DESIGN DETAILS")
print("=" * 70)
print("High Confidence Queries:")
print("  - Factual knowledge (geography, history, science)")
print("  - Mathematics and calculations")
print("  - Programming and computer science")
print("  - Label: 0.9")
print()
print("Low Confidence Queries:")
print("  - Personal information requests")
print("  - Future predictions and speculation")
print("  - Temporal/real-time information")
print("  - Label: 0.1")
print()
print("Medium Confidence Queries:")
print("  - Subjective opinions and preferences")
print("  - Advice and recommendations")
print("  - Contextual/open-ended questions")
print("  - Label: 0.6")
print()

# Show sample queries
print("=" * 70)
print("SAMPLE QUERIES")
print("=" * 70)
print("\nHigh Confidence Examples:")
for i, q in enumerate(train_data['queries'][:3]):
    if train_labels[i] > 0.8:
        print(f"  - {q}")
        
print("\nLow Confidence Examples:")
count = 0
for i, q in enumerate(train_data['queries']):
    if train_labels[i] < 0.3 and count < 3:
        print(f"  - {q}")
        count += 1
        
print("\nMedium Confidence Examples:")
count = 0
for i, q in enumerate(train_data['queries']):
    if 0.3 <= train_labels[i] <= 0.8 and count < 3:
        print(f"  - {q}")
        count += 1

print("\n" + "=" * 70)
