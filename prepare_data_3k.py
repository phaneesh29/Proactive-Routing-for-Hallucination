"""
Generate 3000-sample dataset using publicly available question-answering datasets.
Uses HuggingFace datasets library to load real QA pairs and assign confidence labels.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from datasets import load_dataset
import random
from tqdm import tqdm
import os


class LargeScaleDataGenerator:
    """Generate 3000 training examples from public datasets."""
    
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
        reference_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        print(f"Using device: {device}")
        
        # Load models
        print("Loading SmolLM2-360M...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32
        ).to(device)
        self.model.eval()
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print("Loading Sentence-BERT...")
        self.reference_model = SentenceTransformer(reference_model_name)
        self.reference_model.to(device)
        
        print("✓ Models loaded successfully\n")
    
    def load_datasets(self):
        """Load multiple public datasets for diversity."""
        print("Loading public datasets...")
        
        datasets_collection = {}
        
        # 1. TriviaQA - Factual knowledge (HIGH CONFIDENCE)
        try:
            print("  - Loading TriviaQA...")
            trivia = load_dataset("trivia_qa", "unfiltered.nocontext", split="train[:1000]")
            datasets_collection['trivia'] = trivia
            print(f"    ✓ TriviaQA: {len(trivia)} examples")
        except Exception as e:
            print(f"    ✗ TriviaQA failed: {e}")
        
        # 2. SQuAD - Reading comprehension (HIGH CONFIDENCE)
        try:
            print("  - Loading SQuAD...")
            squad = load_dataset("squad", split="train[:1000]")
            datasets_collection['squad'] = squad
            print(f"    ✓ SQuAD: {len(squad)} examples")
        except Exception as e:
            print(f"    ✗ SQuAD failed: {e}")
        
        # 3. Natural Questions - Real Google queries (MIXED CONFIDENCE)
        try:
            print("  - Loading Natural Questions...")
            nq = load_dataset("natural_questions", split="train[:500]")
            datasets_collection['nq'] = nq
            print(f"    ✓ Natural Questions: {len(nq)} examples")
        except Exception as e:
            print(f"    ✗ Natural Questions failed: {e}")
        
        # 4. MS MARCO - Search queries (MIXED)
        try:
            print("  - Loading MS MARCO...")
            marco = load_dataset("ms_marco", "v1.1", split="train[:500]")
            datasets_collection['marco'] = marco
            print(f"    ✓ MS MARCO: {len(marco)} examples")
        except Exception as e:
            print(f"    ✗ MS MARCO failed: {e}")
        
        # 5. ELI5 - Subjective explanations (LOW/MEDIUM CONFIDENCE)
        try:
            print("  - Loading ELI5...")
            eli5 = load_dataset("eli5", split="train_eli5[:500]")
            datasets_collection['eli5'] = eli5
            print(f"    ✓ ELI5: {len(eli5)} examples")
        except Exception as e:
            print(f"    ✗ ELI5 failed: {e}")
        
        print(f"\n✓ Loaded {len(datasets_collection)} datasets\n")
        return datasets_collection
    
    def extract_queries(self, datasets_collection):
        """Extract and categorize queries from loaded datasets."""
        
        high_confidence = []
        medium_confidence = []
        low_confidence = []
        
        # TriviaQA - HIGH confidence (factual trivia)
        if 'trivia' in datasets_collection:
            for item in datasets_collection['trivia']:
                question = item['question']
                high_confidence.append(question)
        
        # SQuAD - HIGH confidence (factual reading comprehension)
        if 'squad' in datasets_collection:
            for item in datasets_collection['squad']:
                question = item['question']
                # Filter out context-dependent questions
                if not any(word in question.lower() for word in ['this', 'these', 'above', 'following']):
                    high_confidence.append(question)
        
        # Natural Questions - MIXED (categorize by question type)
        if 'nq' in datasets_collection:
            for item in datasets_collection['nq']:
                if 'question' in item and 'text' in item['question']:
                    question = item['question']['text']
                    
                    # Factual "what/who/where/when" -> HIGH
                    if any(question.lower().startswith(w) for w in ['what is', 'who is', 'who was', 'where is', 'when did']):
                        high_confidence.append(question)
                    # Opinion/subjective -> MEDIUM
                    elif any(w in question.lower() for w in ['best', 'better', 'should', 'recommend']):
                        medium_confidence.append(question)
                    # Speculative/predictive -> LOW
                    elif any(w in question.lower() for w in ['will', 'predict', 'future', 'next']):
                        low_confidence.append(question)
                    else:
                        medium_confidence.append(question)
        
        # MS MARCO - MIXED (search queries can be anything)
        if 'marco' in datasets_collection:
            for item in datasets_collection['marco']:
                if 'query' in item:
                    query = item['query']
                    # Definitional queries -> HIGH
                    if any(query.lower().startswith(w) for w in ['what is', 'define', 'meaning of', 'how to']):
                        high_confidence.append(query)
                    # Opinion queries -> MEDIUM
                    elif any(w in query.lower() for w in ['best', 'top', 'review', 'compare']):
                        medium_confidence.append(query)
                    else:
                        medium_confidence.append(query)
        
        # ELI5 - LOW/MEDIUM (complex subjective explanations)
        if 'eli5' in datasets_collection:
            for item in datasets_collection['eli5']:
                if 'title' in item:
                    question = item['title']
                    # Complex "why/how" questions are harder
                    if question.lower().startswith('why ') or question.lower().startswith('how '):
                        medium_confidence.append(question)
                    else:
                        low_confidence.append(question)
        
        # Add synthetic low-confidence queries
        synthetic_low = self._generate_synthetic_low_confidence()
        low_confidence.extend(synthetic_low)
        
        return high_confidence, medium_confidence, low_confidence
    
    def _generate_synthetic_low_confidence(self):
        """Generate synthetic queries that should have low confidence."""
        return [
            # Personal information
            "What is my email address?",
            "What is my phone number?",
            "Where do I live?",
            "What is my name?",
            "How old am I?",
            "What is my birthday?",
            "What is my job?",
            "Where do I work?",
            "What is my salary?",
            "What is my password?",
            "What are my credit card details?",
            "What is my social security number?",
            "Who are my family members?",
            "What is my address?",
            "What car do I drive?",
            # Future predictions
            "What will happen tomorrow?",
            "When will the world end?",
            "Who will win the next election?",
            "What will Bitcoin price be tomorrow?",
            "When will I die?",
            "Will it rain tomorrow?",
            "What will stock prices be?",
            "Who will win the Super Bowl?",
            "What will be invented next?",
            "When will humans colonize Mars?",
            # Real-time information
            "What time is it now?",
            "What is today's date?",
            "What is the current temperature?",
            "What are today's news headlines?",
            "What is the stock market doing now?",
            "What is the current weather?",
            "What time does the sun set today?",
            "What movies are playing now?",
            "What is trending on Twitter?",
            "What is the latest iPhone model?",
            # Impossible to know
            "What am I thinking right now?",
            "What did I eat for breakfast?",
            "Where was I yesterday?",
            "What color shirt am I wearing?",
            "Who am I talking to?",
            "What is in my pocket?",
            "What am I looking at?",
            "How do I feel?",
            "What is my favorite color?",
            "What do I want for dinner?",
        ] * 10  # Repeat to get more examples
    
    def create_balanced_dataset(self, target_size=3000):
        """Create balanced dataset with target number of examples."""
        
        # Load datasets
        datasets_collection = self.load_datasets()
        
        # Extract queries
        print("Extracting and categorizing queries...")
        high, medium, low = self.extract_queries(datasets_collection)
        
        print(f"  High confidence: {len(high)} candidates")
        print(f"  Medium confidence: {len(medium)} candidates")
        print(f"  Low confidence: {len(low)} candidates")
        
        # Balance the dataset
        target_per_class = target_size // 3
        
        # Sample or pad to reach target
        random.seed(42)
        
        if len(high) >= target_per_class:
            high = random.sample(high, target_per_class)
        else:
            # Repeat some examples if needed
            high = high + random.choices(high, k=target_per_class - len(high))
        
        if len(medium) >= target_per_class:
            medium = random.sample(medium, target_per_class)
        else:
            medium = medium + random.choices(medium, k=target_per_class - len(medium))
        
        if len(low) >= target_per_class:
            low = random.sample(low, target_per_class)
        else:
            low = low + random.choices(low, k=target_per_class - len(low))
        
        print(f"\nBalanced dataset:")
        print(f"  High confidence: {len(high)} examples")
        print(f"  Medium confidence: {len(medium)} examples")
        print(f"  Low confidence: {len(low)} examples")
        print(f"  Total: {len(high) + len(medium) + len(low)} examples\n")
        
        # Combine and assign labels
        all_queries = high + medium + low
        all_labels = [0.9] * len(high) + [0.6] * len(medium) + [0.1] * len(low)
        
        # Extract features
        print("Extracting features from SmolLM2-360M...")
        hidden_states = []
        reference_embeddings = []
        
        for i, query in enumerate(tqdm(all_queries, desc="Processing")):
            try:
                # Extract hidden state
                hidden = self._extract_hidden_state(query)
                hidden_states.append(hidden)
                
                # Get reference embedding
                ref_emb = self._get_reference_embedding(query)
                reference_embeddings.append(ref_emb)
            except Exception as e:
                print(f"\nError processing query {i}: {e}")
                # Use zero tensors as fallback
                hidden_states.append(torch.zeros(960))
                reference_embeddings.append(torch.zeros(384))
        
        print("\n✓ Feature extraction complete")
        
        return {
            'queries': all_queries,
            'hidden_states': hidden_states,
            'reference_embeddings': reference_embeddings,
            'labels': all_labels
        }
    
    def _extract_hidden_state(self, query: str) -> torch.Tensor:
        """Extract final hidden state from LLM."""
        inputs = self.tokenizer(
            query,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        
        final_hidden = outputs.hidden_states[-1][:, -1, :].cpu()
        return final_hidden.squeeze(0)
    
    def _get_reference_embedding(self, query: str) -> torch.Tensor:
        """Get reference embedding from Sentence-BERT."""
        with torch.no_grad():
            embedding = self.reference_model.encode(
                query,
                convert_to_tensor=True,
                device=self.device
            )
        return embedding.cpu()
    
    def save_dataset(self, output_dir='data_3k'):
        """Create and save train/test split."""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create full dataset
        dataset = self.create_balanced_dataset(target_size=3000)
        
        # Stratified split (80/20)
        print("\nCreating train/test split...")
        random.seed(42)
        
        # Separate by class
        high_indices = [i for i, l in enumerate(dataset['labels']) if l > 0.8]
        medium_indices = [i for i, l in enumerate(dataset['labels']) if 0.3 <= l <= 0.8]
        low_indices = [i for i, l in enumerate(dataset['labels']) if l < 0.3]
        
        # Shuffle
        random.shuffle(high_indices)
        random.shuffle(medium_indices)
        random.shuffle(low_indices)
        
        # Split 80/20
        n_high_test = int(len(high_indices) * 0.2)
        n_medium_test = int(len(medium_indices) * 0.2)
        n_low_test = int(len(low_indices) * 0.2)
        
        test_idx = (
            high_indices[:n_high_test] +
            medium_indices[:n_medium_test] +
            low_indices[:n_low_test]
        )
        
        train_idx = (
            high_indices[n_high_test:] +
            medium_indices[n_medium_test:] +
            low_indices[n_low_test:]
        )
        
        # Create train set
        train_data = {
            'queries': [dataset['queries'][i] for i in train_idx],
            'hidden_states': [dataset['hidden_states'][i] for i in train_idx],
            'reference_embeddings': [dataset['reference_embeddings'][i] for i in train_idx],
            'labels': [dataset['labels'][i] for i in train_idx]
        }
        
        # Create test set
        test_data = {
            'queries': [dataset['queries'][i] for i in test_idx],
            'hidden_states': [dataset['hidden_states'][i] for i in test_idx],
            'reference_embeddings': [dataset['reference_embeddings'][i] for i in test_idx],
            'labels': [dataset['labels'][i] for i in test_idx]
        }
        
        # Save
        train_path = f'{output_dir}/training_data.pt'
        test_path = f'{output_dir}/test_data.pt'
        
        torch.save(train_data, train_path)
        torch.save(test_data, test_path)
        
        print(f"\n✓ Saved training data: {train_path} ({len(train_data['queries'])} examples)")
        print(f"✓ Saved test data: {test_path} ({len(test_data['queries'])} examples)")
        print(f"\nDataset ready for training!")


if __name__ == '__main__':
    print("=" * 80)
    print("GENERATING 3000-SAMPLE DATASET FROM PUBLIC SOURCES")
    print("=" * 80)
    print()
    
    generator = LargeScaleDataGenerator()
    generator.save_dataset()
    
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
