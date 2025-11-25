"""
Prepare data from CSV for confidence estimation training.
- Reads CSV with columns: id, prompt, ground_truth, generated_answer, similarity_score, confidence_level
- Extracts features and saves train/test splits as .pt files
"""

import pandas as pd
import torch
import os
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer


def main(csv_path, train_path='data/training_data_csv.pt', test_path='data/test_data_csv.pt', test_size=0.2, random_seed=42):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} examples from {csv_path}")

    # Load models
    model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
    reference_model_name = "sentence-transformers/all-MiniLM-L6-v2"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32, device_map=device)
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    reference_model = SentenceTransformer(reference_model_name)
    reference_model.to(device)

    # Extract features
    queries = df['prompt'].tolist()
    similarity_scores = df['similarity_score'].tolist()
    hidden_states = []
    reference_embeddings = []
    labels = []


    for i, query in enumerate(queries):
        # Tokenize and get hidden state (last token)
        inputs = tokenizer(query, return_tensors='pt', padding=True, truncation=True, max_length=64)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
            last_hidden = outputs.hidden_states[-1][:, -1, :].squeeze(0).cpu()
        hidden_states.append(last_hidden)

        # Reference embedding
        ref_emb = reference_model.encode([query], convert_to_tensor=True, device=device).cpu().squeeze(0)
        reference_embeddings.append(ref_emb)

        # Use similarity_score as label
        labels.append(float(similarity_scores[i]))

        if (i+1) % 20 == 0:
            print(f"Processed {i+1}/{len(queries)}")

    # Train/test split
    idxs = list(range(len(queries)))
    train_idx, test_idx = train_test_split(idxs, test_size=test_size, random_state=random_seed)

    def subset(indices):
        return {
            'queries': [queries[i] for i in indices],
            'hidden_states': [hidden_states[i] for i in indices],
            'reference_embeddings': [reference_embeddings[i] for i in indices],
            'labels': [labels[i] for i in indices]
        }

    train_data = subset(train_idx)
    test_data = subset(test_idx)

    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    torch.save(train_data, train_path)
    torch.save(test_data, test_path)
    print(f"✓ Saved train set to {train_path}")
    print(f"✓ Saved test set to {test_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True, help='Path to CSV file')
    parser.add_argument('--train_path', type=str, default='data/training_data_csv.pt')
    parser.add_argument('--test_path', type=str, default='data/test_data_csv.pt')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--random_seed', type=int, default=42)
    args = parser.parse_args()
    main(args.csv, args.train_path, args.test_path, args.test_size, args.random_seed)
