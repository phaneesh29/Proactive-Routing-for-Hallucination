"""Quick diagnostic to check confidence distribution"""
import torch
import numpy as np
from confidence_estimation import ProjectionNetwork, ConfidencePredictor

def apply_temperature(prob: float, temperature: float) -> float:
    """Apply learned temperature to a scalar probability."""
    prob = float(np.clip(prob, 1e-6, 1 - 1e-6))
    logit = np.log(prob / (1 - prob))
    scaled_logit = logit / max(temperature, 1e-6)
    return 1 / (1 + np.exp(-scaled_logit))

device = torch.device('cpu')
test_data = torch.load('data/test_data.pt')

projection_net = ProjectionNetwork(input_dim=960, output_dim=384).to(device)
confidence_predictor = ConfidencePredictor(input_dim=960).to(device)

checkpoint = torch.load('models/confidence_model.pt', map_location=device, weights_only=False)
projection_net.load_state_dict(checkpoint['projection_network_state'])
confidence_predictor.load_state_dict(checkpoint['confidence_predictor_state'])

projection_net.eval()
confidence_predictor.eval()

temperature = checkpoint.get('temperature', 1.0)

raw_confs = []
calibrated_confs = []
ground_truth = []

with torch.no_grad():
    for i in range(len(test_data['queries'])):
        hidden = test_data['hidden_states'][i].unsqueeze(0).to(device)
        conf = confidence_predictor(hidden).item()
        calibrated = apply_temperature(conf, temperature)
        
        raw_confs.append(conf)
        calibrated_confs.append(calibrated)
        ground_truth.append(1 if test_data['labels'][i] < 0.3 else 0)

raw_confs = np.array(raw_confs)
calibrated_confs = np.array(calibrated_confs)
ground_truth = np.array(ground_truth)

print("RAW CONFIDENCES:")
print(f"  Mean: {raw_confs.mean():.3f}, Std: {raw_confs.std():.3f}")
print(f"  Min: {raw_confs.min():.3f}, Max: {raw_confs.max():.3f}")
print(f"  Hallucinations - Mean: {raw_confs[ground_truth==1].mean():.3f}")
print(f"  Reliable      - Mean: {raw_confs[ground_truth==0].mean():.3f}")

print("\nCALIBRATED CONFIDENCES (T={:.3f}):".format(temperature))
print(f"  Mean: {calibrated_confs.mean():.3f}, Std: {calibrated_confs.std():.3f}")
print(f"  Min: {calibrated_confs.min():.3f}, Max: {calibrated_confs.max():.3f}")
print(f"  Hallucinations - Mean: {calibrated_confs[ground_truth==1].mean():.3f}")
print(f"  Reliable      - Mean: {calibrated_confs[ground_truth==0].mean():.3f}")

print("\nDISTRIBUTION (Calibrated):")
print(f"  < 0.01: {np.sum(calibrated_confs < 0.01)} ({np.sum(calibrated_confs < 0.01)/len(calibrated_confs)*100:.1f}%)")
print(f"  < 0.1:  {np.sum(calibrated_confs < 0.1)} ({np.sum(calibrated_confs < 0.1)/len(calibrated_confs)*100:.1f}%)")
print(f"  < 0.5:  {np.sum(calibrated_confs < 0.5)} ({np.sum(calibrated_confs < 0.5)/len(calibrated_confs)*100:.1f}%)")
print(f"  > 0.9:  {np.sum(calibrated_confs > 0.9)} ({np.sum(calibrated_confs > 0.9)/len(calibrated_confs)*100:.1f}%)")
print(f"  > 0.99: {np.sum(calibrated_confs > 0.99)} ({np.sum(calibrated_confs > 0.99)/len(calibrated_confs)*100:.1f}%)")

# Test different thresholds
print("\nTHRESHOLD SENSITIVITY:")
for thresh in [0.01, 0.1, 0.3, 0.381, 0.5, 0.7, 0.9]:
    preds = (calibrated_confs < thresh).astype(int)
    tp = np.sum((ground_truth == 1) & (preds == 1))
    fp = np.sum((ground_truth == 0) & (preds == 1))
    fn = np.sum((ground_truth == 1) & (preds == 0))
    tn = np.sum((ground_truth == 0) & (preds == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"  {thresh:.3f}: F1={f1:.3f}, P={precision:.3f}, R={recall:.3f}, Routed to cloud={np.sum(preds)}")
