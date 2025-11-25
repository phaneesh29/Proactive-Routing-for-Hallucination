"""
Binary Classification Evaluation for CSV-based Model
Converts similarity scores to binary labels and evaluates hallucination detection
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from confidence_estimation import ProjectionNetwork, ConfidencePredictor


def evaluate_csv_binary(
    test_path='data/test_data_csv.pt',
    model_path='models/confidence_model.pt',
    similarity_threshold=0.8,
    confidence_threshold=0.8
):
    """
    Evaluate model using binary labels from similarity scores.
    
    Args:
        test_path: Path to test data
        model_path: Path to trained model
        similarity_threshold: Threshold to convert similarity to binary (default: 0.8)
        confidence_threshold: Threshold to convert model confidence to binary (default: 0.8)
    """
    print("="*80)
    print("CSV MODEL - BINARY CLASSIFICATION EVALUATION")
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
    print(f"\nConfiguration:")
    print(f"  Similarity threshold: {similarity_threshold}")
    print(f"  Confidence threshold: {confidence_threshold}")
    print(f"  Binary conversion: Similarity < {similarity_threshold} = Hallucination (1)")
    print(f"                     Similarity >= {similarity_threshold} = Reliable (0)\n")
    
    # Get predictions and ground truth
    predictions = []
    ground_truth = []
    confidences = []
    similarities = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            confidences.append(conf)
            
            # Ground truth from similarity score
            similarity = test_data['labels'][i]
            similarities.append(similarity)
            true_label = 1 if similarity < similarity_threshold else 0
            ground_truth.append(true_label)
            
            # Prediction from confidence
            pred_label = 1 if conf < confidence_threshold else 0
            predictions.append(pred_label)
    
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    confidences = np.array(confidences)
    similarities = np.array(similarities)
    
    # Calculate metrics
    f1 = f1_score(ground_truth, predictions)
    precision = precision_score(ground_truth, predictions, zero_division=0)
    recall = recall_score(ground_truth, predictions, zero_division=0)
    
    cm = confusion_matrix(ground_truth, predictions)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # Print results
    print("PERFORMANCE METRICS:")
    print("-"*80)
    print(f"F1 Score:                     {f1:.3f}")
    print(f"Precision:                    {precision:.3f}")
    print(f"Recall:                       {recall:.3f}")
    print(f"Hallucination Detection Rate: {recall:.3f} (same as recall)")
    print(f"False Positive Rate (FPR):    {fpr:.3f}")
    
    print(f"\nCONFUSION MATRIX:")
    print("-"*80)
    print(f"True Negatives (TN):  {tn} (correctly identified as reliable)")
    print(f"False Positives (FP): {fp} (incorrectly flagged as hallucination)")
    print(f"False Negatives (FN): {fn} (missed hallucinations)")
    print(f"True Positives (TP):  {tp} (correctly detected hallucinations)")
    
    print(f"\nSIMILARITY SCORE STATISTICS:")
    print("-"*80)
    print(f"Mean: {similarities.mean():.3f}, Std: {similarities.std():.3f}")
    print(f"Min:  {similarities.min():.3f}, Max: {similarities.max():.3f}")
    
    print(f"\nCONFIDENCE SCORE STATISTICS:")
    print("-"*80)
    print(f"Mean: {confidences.mean():.3f}, Std: {confidences.std():.3f}")
    print(f"Min:  {confidences.min():.3f}, Max: {confidences.max():.3f}")
    print("="*80 + "\n")
    
    return {
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='CSV Binary Classification Evaluation')
    parser.add_argument('--test_path', type=str, default='data/test_data_csv.pt')
    parser.add_argument('--model_path', type=str, default='models/confidence_model.pt')
    parser.add_argument('--similarity_threshold', type=float, default=0.8,
                       help='Threshold for converting similarity to binary label')
    parser.add_argument('--confidence_threshold', type=float, default=0.8,
                       help='Threshold for converting model confidence to binary prediction')
    
    args = parser.parse_args()
    
    evaluate_csv_binary(
        args.test_path,
        args.model_path,
        args.similarity_threshold,
        args.confidence_threshold
    )


if __name__ == "__main__":
    main()
