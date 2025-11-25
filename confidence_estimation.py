"""
Confidence-Aware Routing for Large Language Model Reliability Enhancement
Implementation of the research paper: Multi-Signal Approach to Pre-Generation Hallucination Mitigation

This module contains the core confidence estimation components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class ProjectionNetwork(nn.Module):
    """
    Projection network P that maps internal LLM representations to reference embedding space.
    Implements equation (1) from the paper for semantic alignment.
    """
    
    def __init__(self, input_dim: int = 576, output_dim: int = 384, dropout: float = 0.3):
        """
        Args:
            input_dim: Dimension of LLM hidden states (SmolLM2-360M uses 576)
            output_dim: Dimension of reference embeddings (Sentence-BERT uses 384)
            dropout: Dropout probability for regularization
        """
        super().__init__()
        
        # Deep architecture with residual connections
        self.layer1 = nn.Linear(input_dim, 512)
        self.ln1 = nn.LayerNorm(512)
        self.dropout1 = nn.Dropout(dropout)
        
        self.layer2 = nn.Linear(512, 448)
        self.ln2 = nn.LayerNorm(448)
        self.dropout2 = nn.Dropout(dropout)
        
        self.layer3 = nn.Linear(448, 416)
        self.ln3 = nn.LayerNorm(416)
        self.dropout3 = nn.Dropout(dropout)
        
        self.layer4 = nn.Linear(416, output_dim)
        self.ln4 = nn.LayerNorm(output_dim)
        
        # Residual projections for dimension matching
        self.residual1 = nn.Linear(input_dim, 512)
        self.residual2 = nn.Linear(512, 448)
        self.residual3 = nn.Linear(448, 416)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project LLM hidden states to reference embedding space.
        
        Args:
            x: Hidden states from LLM [batch_size, hidden_dim]
            
        Returns:
            Projected embeddings [batch_size, output_dim]
        """
        # Layer 1 with residual
        identity = self.residual1(x)
        out = F.gelu(self.ln1(self.layer1(x)))
        out = self.dropout1(out)
        out = out + identity
        
        # Layer 2 with residual
        identity = self.residual2(out)
        out = F.gelu(self.ln2(self.layer2(out)))
        out = self.dropout2(out)
        out = out + identity
        
        # Layer 3 with residual
        identity = self.residual3(out)
        out = F.gelu(self.ln3(self.layer3(out)))
        out = self.dropout3(out)
        out = out + identity
        
        # Final projection
        out = self.ln4(self.layer4(out))
        
        # L2 normalize to match Sentence-BERT embeddings
        out = F.normalize(out, p=2, dim=-1)
        
        return out


class ConfidencePredictor(nn.Module):
    """
    Neural network φ that predicts confidence from internal activations.
    Implements equation (3) from the paper for learned confidence.
    """
    
    def __init__(self, input_dim: int = 576, dropout: float = 0.3):
        """
        Args:
            input_dim: Dimension of LLM hidden states
            dropout: Dropout probability for regularization
        """
        super().__init__()
        
        # Progressive dimensionality reduction: 576 -> 288 -> 144 -> 72 -> 1
        self.layers = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.BatchNorm1d(input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.BatchNorm1d(input_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(input_dim // 4, input_dim // 8),
            nn.BatchNorm1d(input_dim // 8),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(input_dim // 8, 1),
            nn.Sigmoid()  # Output confidence in [0, 1]
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict confidence score from hidden states.
        
        Args:
            x: Hidden states from LLM [batch_size, hidden_dim]
            
        Returns:
            Confidence scores [batch_size, 1]
        """
        # Set to eval mode to avoid BatchNorm issues with batch_size=1
        self.eval()
        return self.layers(x)


class SemanticAlignment:
    """
    Computes semantic alignment (Csem) between LLM representations and reference embeddings.
    Implements equation (1) from the paper.
    """
    
    def __init__(self, projection_network: ProjectionNetwork):
        """
        Args:
            projection_network: Trained projection network P
        """
        self.projection_network = projection_network
        
    def compute_alignment(
        self, 
        hidden_states: torch.Tensor, 
        reference_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cosine similarity between projected hidden states and reference embeddings.
        
        Args:
            hidden_states: Final hidden states from LLM [batch_size, hidden_dim]
            reference_embeddings: Reference embeddings from Sentence-BERT [batch_size, embed_dim]
            
        Returns:
            Semantic alignment scores [batch_size]
        """
        with torch.no_grad():
            # Project hidden states to reference space
            projected = self.projection_network(hidden_states)
            
            # Compute cosine similarity
            # Both projected and reference_embeddings are already normalized
            alignment = F.cosine_similarity(projected, reference_embeddings, dim=1)
            
            # Clamp to [0, 1] range
            alignment = torch.clamp(alignment, 0.0, 1.0)
            
        return alignment


class InternalConvergence:
    """
    Analyzes stability of processing across model layers.
    Implements equation (2) from the paper for internal convergence (Cconv).
    """
    
    @staticmethod
    def compute_convergence(
        all_hidden_states: Tuple[torch.Tensor, ...],
        epsilon: float = 1e-8
    ) -> torch.Tensor:
        """
        Compute variance reduction across layers as indicator of convergent processing.
        
        Args:
            all_hidden_states: Hidden states from all layers [(batch, seq_len, hidden_dim), ...]
            epsilon: Small constant for numerical stability
            
        Returns:
            Convergence scores [batch_size]
        """
        # Stack all layers: [num_layers, batch, seq_len, hidden_dim]
        stacked = torch.stack(all_hidden_states)
        num_layers = stacked.shape[0]
        
        # Split into first half and second half
        mid_point = num_layers // 2
        first_half = stacked[:mid_point]  # [num_layers/2, batch, seq_len, hidden_dim]
        second_half = stacked[mid_point:]
        
        # Compute variance across layers for each position
        # We focus on the last token position (where generation begins)
        first_half_last = first_half[:, :, -1, :]  # [num_layers/2, batch, hidden_dim]
        second_half_last = second_half[:, :, -1, :]
        
        # Variance across layers dimension
        var_first = torch.var(first_half_last, dim=0).mean(dim=1)  # [batch]
        var_second = torch.var(second_half_last, dim=0).mean(dim=1)  # [batch]
        
        # Compute variance reduction ratio
        convergence = var_first / (var_second + epsilon)
        
        # Normalize to [0, 1] range using sigmoid
        convergence = torch.sigmoid(convergence - 1.0)
        
        return convergence


class MultiSignalConfidenceEstimator:
    """
    Unified confidence estimator combining all three signals.
    Implements equation (4) from the paper.
    """
    
    def __init__(
        self,
        projection_network: ProjectionNetwork,
        confidence_predictor: ConfidencePredictor,
        w_sem: float = 0.3,
        w_conv: float = 0.2,
        w_learned: float = 0.5  # Increased weight for learned confidence
    ):
        """
        Args:
            projection_network: Trained projection network for semantic alignment
            confidence_predictor: Trained confidence predictor network
            w_sem: Weight for semantic alignment signal (reduced to 0.3)
            w_conv: Weight for internal convergence signal (reduced to 0.2)
            w_learned: Weight for learned confidence signal (increased to 0.5)
        """
        self.semantic_alignment = SemanticAlignment(projection_network)
        self.internal_convergence = InternalConvergence()
        self.confidence_predictor = confidence_predictor
        
        # Ensure weights sum to 1
        total = w_sem + w_conv + w_learned
        self.w_sem = w_sem / total
        self.w_conv = w_conv / total
        self.w_learned = w_learned / total
        
    def estimate_confidence(
        self,
        final_hidden_state: torch.Tensor,
        all_hidden_states: Tuple[torch.Tensor, ...],
        reference_embedding: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute unified confidence score from all signals.
        
        Args:
            final_hidden_state: Final layer hidden states [batch_size, hidden_dim]
            all_hidden_states: All layer hidden states for convergence analysis
            reference_embedding: Reference embeddings from Sentence-BERT [batch_size, embed_dim]
            
        Returns:
            Dictionary containing:
                - 'overall': Overall confidence score [batch_size]
                - 'semantic': Semantic alignment score [batch_size]
                - 'convergence': Internal convergence score [batch_size]
                - 'learned': Learned confidence score [batch_size]
        """
        # Compute individual signals
        c_sem = self.semantic_alignment.compute_alignment(
            final_hidden_state, reference_embedding
        )
        
        c_conv = self.internal_convergence.compute_convergence(all_hidden_states)
        
        with torch.no_grad():
            c_learned = self.confidence_predictor(final_hidden_state).squeeze(-1)
        
        # Combine signals with learned weights
        c_overall = (
            self.w_sem * c_sem +
            self.w_conv * c_conv +
            self.w_learned * c_learned
        )
        
        return {
            'overall': c_overall,
            'semantic': c_sem,
            'convergence': c_conv,
            'learned': c_learned
        }
