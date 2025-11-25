"""
SmolLM2-360M Minimal Training & Evaluation Script
Complete pipeline in one file
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
import json
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from confidence_estimation import ProjectionNetwork, ConfidencePredictor


class ConfidenceDataset(Dataset):
    """Simple dataset wrapper."""
    def __init__(self, data_path):
        self.data = torch.load(data_path)
        self.hidden_states = torch.stack(self.data['hidden_states'])
        self.reference_embeddings = torch.stack(self.data['reference_embeddings'])
        self.labels = torch.tensor(self.data['labels'], dtype=torch.float32)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'hidden_state': self.hidden_states[idx],
            'reference_embedding': self.reference_embeddings[idx],
            'label': self.labels[idx]
        }


class TemperatureScaler(nn.Module):
    """Learn a single temperature parameter for calibration."""
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temperature = torch.exp(self.log_temperature)
        return logits / temperature

    def temperature(self) -> float:
        return torch.exp(self.log_temperature).item()


def _logit_from_prob(probabilities: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Convert probabilities to logits with numerical stability."""
    clipped = probabilities.clamp(eps, 1 - eps)
    return torch.log(clipped / (1 - clipped))


def fit_temperature(confidence_predictor: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    """
    Fit temperature scaling on validation data to improve calibration.
    
    Returns:
        Learned temperature scalar.
    """
    confidence_predictor.eval()
    logits = []
    labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            hidden = batch['hidden_state'].to(device)
            conf = confidence_predictor(hidden).squeeze()
            logits.append(_logit_from_prob(conf).cpu())
            
            # Binary label: 1 for correct response (>= 0.3), 0 for hallucination
            lbl = (batch['label'] >= 0.3).float()
            labels.append(lbl.cpu())
    
    logits = torch.cat(logits).unsqueeze(1).to(device)
    labels = torch.cat(labels).unsqueeze(1).to(device)
    
    scaler = TemperatureScaler().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.LBFGS(scaler.parameters(), lr=0.25, max_iter=50)
    
    def _closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss
    
    optimizer.step(_closure)
    return scaler.temperature()


def apply_temperature(prob: float, temperature: float) -> float:
    """Apply learned temperature to a scalar probability."""
    prob = float(np.clip(prob, 1e-6, 1 - 1e-6))
    logit = np.log(prob / (1 - prob))
    scaled_logit = logit / max(temperature, 1e-6)
    return 1 / (1 + np.exp(-scaled_logit))


def compute_calibration_metrics(confidences: np.ndarray, correctness: np.ndarray, num_bins: int = 10):
    """
    Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
    
    Args:
        confidences: Predicted probabilities of being correct.
        correctness: Binary ground truth (1=correct, 0=incorrect).
    """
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


def train_model(epochs=100, lr=1e-4, train_path='data/training_data.pt'):
    """Train the confidence model."""
    print("="*80)
    print("TRAINING SMOLLM2-360M CONFIDENCE MODEL")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load data
    train_dataset = ConfidenceDataset(train_path)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False)
    
    print(f"Training: {len(train_subset)} examples")
    print(f"Validation: {len(val_subset)} examples\n")
    
    # Initialize models
    projection_net = ProjectionNetwork(input_dim=960, output_dim=384).to(device)
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    
    # Optimizer and loss
    params = list(projection_net.parameters()) + list(confidence_predictor.parameters())
    optimizer = optim.AdamW(params, lr=lr, weight_decay=5e-5)
    mse_loss = nn.MSELoss()
    
    best_val_loss = float('inf')
    checkpoint_path = 'models/confidence_model.pt'
    
    # Training loop
    for epoch in range(epochs):
        # Train
        projection_net.train()
        confidence_predictor.train()
        train_losses = []
        
        for batch in train_loader:
            hidden = batch['hidden_state'].to(device)
            ref_embed = batch['reference_embedding'].to(device)
            labels = batch['label'].to(device)
            
            projected = projection_net(hidden)
            confidence = confidence_predictor(hidden).squeeze()
            
            semantic_loss = mse_loss(projected, ref_embed)
            confidence_loss = mse_loss(confidence, labels)
            total_loss = 0.5 * semantic_loss + 0.5 * confidence_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            train_losses.append(total_loss.item())
        
        # Validate
        projection_net.eval()
        confidence_predictor.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                hidden = batch['hidden_state'].to(device)
                ref_embed = batch['reference_embedding'].to(device)
                labels = batch['label'].to(device)
                
                projected = projection_net(hidden)
                confidence = confidence_predictor(hidden).squeeze()
                
                semantic_loss = mse_loss(projected, ref_embed)
                confidence_loss = mse_loss(confidence, labels)
                total_loss = 0.5 * semantic_loss + 0.5 * confidence_loss
                
                val_losses.append(total_loss.item())
        
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:3d}/{epochs}] Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs('models', exist_ok=True)
            torch.save({
                'epoch': epoch,
                'val_loss': avg_val_loss,
                'projection_network_state': projection_net.state_dict(),
                'confidence_predictor_state': confidence_predictor.state_dict(),
                'temperature': 1.0
            }, checkpoint_path)
    
    print(f"\n[OK] Training complete! Best val loss: {best_val_loss:.4f}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    temperature = fit_temperature(confidence_predictor, val_loader, device)
    checkpoint['temperature'] = temperature
    torch.save(checkpoint, checkpoint_path)

    print(f"[OK] Model saved to: {checkpoint_path}")
    print(f"[OK] Temperature scaling complete (T={temperature:.3f})\n")


def evaluate_model(threshold=0.396, test_path='data/test_data.pt', use_temperature=True):
    """Evaluate the trained model."""
    print("="*80)
    print("EVALUATING SMOLLM2-360M MODEL")
    print("="*80)
    
    device = torch.device('cpu')
    
    # Load test data
    test_data = torch.load(test_path)
    print(f"Test examples: {len(test_data['queries'])}\n")
    
    # Load model
    projection_net = ProjectionNetwork(input_dim=960, output_dim=384).to(device)
    confidence_predictor = ConfidencePredictor(input_dim=960).to(device)
    
    checkpoint_path = 'models/confidence_model.pt'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    projection_net.load_state_dict(checkpoint['projection_network_state'])
    confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])
    
    projection_net.eval()
    confidence_predictor.eval()
    
    temperature = checkpoint.get('temperature', 1.0) if use_temperature else 1.0
    print(f"[OK] Model loaded (epoch {checkpoint['epoch']}, val_loss {checkpoint['val_loss']:.4f})")
    print(f"[OK] Using threshold: {threshold}")
    if use_temperature and temperature != 1.0:
        print(f"[OK] Applying temperature scaling (T={temperature:.3f})")
    else:
        print(f"[OK] Temperature scaling disabled (using raw confidences)")
    
    # Get predictions
    predictions = []
    confidences = []
    ground_truth = []
    correctness = []
    
    with torch.no_grad():
        for i in range(len(test_data['queries'])):
            hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
            conf = confidence_predictor(hidden).item()
            calibrated_conf = apply_temperature(conf, temperature)
            confidences.append(calibrated_conf)
            
            # Convert to binary: low confidence (< threshold) = hallucination (1)
            true_label = 1 if test_data['labels'][i] < 0.3 else 0
            pred_label = 1 if calibrated_conf < threshold else 0
            
            predictions.append(pred_label)
            ground_truth.append(true_label)
            correctness.append(1 - true_label)
    
    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)
    confidences = np.array(confidences)
    correctness = np.array(correctness)
    
    # Calculate metrics
    precision = precision_score(ground_truth, predictions)
    recall = recall_score(ground_truth, predictions)
    f1 = f1_score(ground_truth, predictions)
    
    cm = confusion_matrix(ground_truth, predictions)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    print("RESULTS:")
    print("-"*80)
    print(f"F1 Score:                {f1:.3f}")
    print(f"Precision:               {precision:.3f}")
    print(f"Recall:                  {recall:.3f}")
    print(f"Hallucination Detection: {recall:.3f}")
    print(f"False Positive Rate:     {fpr:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"\nConfidence Statistics:")
    print(f"  Mean: {confidences.mean():.3f}, Std: {confidences.std():.3f}")
    print(f"  Min: {confidences.min():.3f}, Max: {confidences.max():.3f}")
    
    calibration = compute_calibration_metrics(confidences, correctness)
    print(f"\nCalibration Metrics:")
    print(f"  ECE: {calibration['ece']:.4f}")
    print(f"  MCE: {calibration['mce']:.4f}")
    print("="*80 + "\n")
    
    return {
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,
        'ece': calibration['ece'],
        'mce': calibration['mce']
    }


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='SmolLM2-360M Training & Evaluation')
    parser.add_argument('--action', choices=['train', 'evaluate', 'both'], default='both',
                       help='Action to perform')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--threshold', type=float, default=0.396, help='Confidence threshold')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--train_path', type=str, default='data/training_data.pt', help='Path to training dataset (.pt)')
    parser.add_argument('--test_path', type=str, default='data/test_data.pt', help='Path to test dataset (.pt)')
    parser.add_argument('--no_temperature', action='store_true', help='Disable temperature scaling (use raw confidences)')
    
    args = parser.parse_args()
    
    if args.action in ['train', 'both']:
        train_model(epochs=args.epochs, lr=args.lr, train_path=args.train_path)
    
    if args.action in ['evaluate', 'both']:
        evaluate_model(threshold=args.threshold, test_path=args.test_path, use_temperature=not args.no_temperature)


if __name__ == "__main__":
    main()

