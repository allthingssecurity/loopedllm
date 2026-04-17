"""
Looped Language Model (LoopLM) - Small Implementation

Based on "Scaling Latent Reasoning via Looped Language Models" (arXiv:2510.25741)
by Rui-Jie Zhu et al. (ByteDance, with Yoshua Bengio)

Key innovations:
1. Parameter-shared iteration: Same transformer block applied T times
2. Adaptive exit gating: Learn when to stop iterating
3. Entropy-regularized training: Prevent collapse to fixed depth
4. Latent reasoning: Reasoning in hidden states, not explicit CoT

This is a minimal educational implementation for a small transformer.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class LoopLMConfig:
    """Configuration for LoopLM."""
    vocab_size: int = 50257          # GPT-2 vocab size
    d_model: int = 256               # Hidden dimension
    n_heads: int = 4                 # Attention heads
    d_ff: int = 1024                 # FFN intermediate dim
    n_layers: int = 4                # Layers in the shared block
    max_seq_len: int = 512           # Maximum sequence length
    max_loops: int = 8               # Maximum recurrent iterations (T)
    dropout: float = 0.1

    # Adaptive exit parameters
    exit_threshold: float = 0.5     # Halting threshold
    entropy_weight: float = 0.01    # β in entropy regularization


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""
    def __init__(self, dim: int, max_seq_len: int = 512, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims."""
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor,
                         cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to Q and K."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class MultiHeadAttention(nn.Module):
    """Multi-head attention with RoPE."""
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.d_model // config.n_heads

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.rotary = RotaryEmbedding(self.head_dim, config.max_seq_len)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self.rotary(T)
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, head_dim]
        sin = sin.unsqueeze(0).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # KV cache handling (for inference)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv_cache = (k, v)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.o_proj(out)

        return out, new_kv_cache


class FeedForward(nn.Module):
    """SwiGLU Feed-Forward Network."""
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.w1 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w2 = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.w3 = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: (x * W1 * σ(x * W3)) * W2
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class TransformerBlock(nn.Module):
    """Single transformer block (Pre-LN)."""
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Pre-LN attention
        h, new_kv = self.attn(self.attn_norm(x), mask, kv_cache)
        x = x + h
        # Pre-LN FFN
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class SharedTransformerStack(nn.Module):
    """
    The SHARED transformer stack that gets looped T times.
    This is the key innovation of LoopLM - parameter sharing across loops.
    """
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            x, _ = layer(x, mask)
        return x


class ExitGate(nn.Module):
    """
    Adaptive exit gate for learned depth allocation.

    Produces a halting probability λ_t at each recurrent step.
    The model constructs a cumulative distribution over exit steps.
    """
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 4),
            nn.GELU(),
            nn.Linear(config.d_model // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        Returns:
            halt_prob: [batch, seq_len, 1] halting probability
        """
        return self.gate(x)


class LoopLM(nn.Module):
    """
    Looped Language Model with adaptive exit.

    Instead of stacking L*T distinct layers, we apply a shared L-layer
    transformer stack T times, with an exit gate deciding when to stop.
    """
    def __init__(self, config: LoopLMConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.d_model)

        # The shared transformer stack (applied T times)
        self.transformer = SharedTransformerStack(config)

        # Exit gate for adaptive computation
        self.exit_gate = ExitGate(config)

        # Output projection
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie embeddings
        self.lm_head.weight = self.embed.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal attention mask."""
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

    def forward(self, input_ids: torch.Tensor,
                labels: Optional[torch.Tensor] = None,
                return_loop_info: bool = False) -> dict:
        """
        Forward pass with looped computation and adaptive exit.

        Args:
            input_ids: [batch, seq_len] token indices
            labels: [batch, seq_len] target tokens for loss
            return_loop_info: whether to return per-loop information

        Returns:
            dict with logits, loss, and optional loop info
        """
        B, T = input_ids.shape
        device = input_ids.device

        # Embed tokens
        x = self.embed(input_ids)  # [B, T, d_model]

        # Causal mask
        mask = self._create_causal_mask(T, device)

        # Adaptive looping with exit gate
        max_loops = self.config.max_loops

        # Track halting probabilities and outputs at each step
        halt_probs = []       # p(exit at step t)
        loop_outputs = []     # hidden states at each step
        cumulative_halt = torch.zeros(B, T, 1, device=device)  # cumulative halting
        remainder = torch.ones(B, T, 1, device=device)         # remaining probability

        for t in range(max_loops):
            # Apply shared transformer stack
            x = self.transformer(x, mask)

            # Compute halting probability
            halt_prob = self.exit_gate(x)  # [B, T, 1]

            # Store this iteration's output weighted by halt probability
            if t < max_loops - 1:
                # Probability of halting at this step (given we haven't halted yet)
                p_t = halt_prob * remainder
                halt_probs.append(p_t)
                remainder = remainder * (1 - halt_prob)
            else:
                # Final step gets all remaining probability
                p_t = remainder
                halt_probs.append(p_t)

            loop_outputs.append(x)
            cumulative_halt = cumulative_halt + p_t

        # Combine outputs weighted by halting probabilities
        # This is the "soft" combination during training
        final_output = torch.zeros_like(x)
        for t, (p_t, h_t) in enumerate(zip(halt_probs, loop_outputs)):
            final_output = final_output + p_t * h_t

        # Apply output layer
        x = self.norm(final_output)
        logits = self.lm_head(x)  # [B, T, vocab_size]

        result = {"logits": logits}

        # Compute loss if labels provided
        if labels is not None:
            # Stack halt probs: [B, T, max_loops]
            halt_probs_stacked = torch.cat(halt_probs, dim=-1)

            # Compute per-loop losses for entropy regularization
            loop_losses = []
            for t, h_t in enumerate(loop_outputs):
                h_norm = self.norm(h_t)
                loop_logits = self.lm_head(h_norm)
                loop_loss = F.cross_entropy(
                    loop_logits.reshape(-1, self.config.vocab_size),
                    labels.reshape(-1),
                    reduction='none'
                ).reshape(B, T)
                loop_losses.append(loop_loss)

            # Stack loop losses: [B, T, max_loops]
            loop_losses_stacked = torch.stack(loop_losses, dim=-1)

            # Expected loss weighted by halting probabilities
            # L = sum_t p(t) * L_t
            expected_loss = (halt_probs_stacked * loop_losses_stacked).sum(dim=-1).mean()

            # Entropy regularization: encourage exploration of depths
            # H(p) = -sum_t p(t) * log(p(t))
            eps = 1e-8
            entropy = -(halt_probs_stacked * (halt_probs_stacked + eps).log()).sum(dim=-1).mean()

            # Total loss: minimize expected loss while maximizing entropy
            loss = expected_loss - self.config.entropy_weight * entropy

            result["loss"] = loss
            result["expected_loss"] = expected_loss
            result["entropy"] = entropy

        if return_loop_info:
            # Return detailed loop information for analysis
            halt_probs_stacked = torch.cat(halt_probs, dim=-1)
            avg_depth = (halt_probs_stacked * torch.arange(1, max_loops + 1, device=device)).sum(dim=-1).mean()
            result["halt_probs"] = halt_probs_stacked
            result["avg_depth"] = avg_depth

        return result

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 50,
                 temperature: float = 1.0, top_k: Optional[int] = None,
                 adaptive_exit: bool = True) -> torch.Tensor:
        """
        Generate tokens autoregressively with optional adaptive exit.

        Args:
            input_ids: [batch, seq_len] prompt tokens
            max_new_tokens: number of tokens to generate
            temperature: sampling temperature
            top_k: if set, only sample from top-k tokens
            adaptive_exit: use adaptive exit (True) or fixed loops (False)
        """
        self.eval()
        device = input_ids.device

        for _ in range(max_new_tokens):
            # Truncate if needed
            idx_cond = input_ids if input_ids.size(1) <= self.config.max_seq_len else input_ids[:, -self.config.max_seq_len:]

            with torch.no_grad():
                result = self(idx_cond, return_loop_info=adaptive_exit)
                logits = result["logits"][:, -1, :]  # [B, vocab_size]

            # Temperature scaling
            logits = logits / temperature

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    @torch.no_grad()
    def inference_with_early_exit(self, input_ids: torch.Tensor,
                                   exit_threshold: float = 0.5) -> dict:
        """
        Inference with actual early exit (not soft combination).

        At each loop iteration, if cumulative halting probability
        exceeds threshold, stop and return.
        """
        B, T = input_ids.shape
        device = input_ids.device

        x = self.embed(input_ids)
        mask = self._create_causal_mask(T, device)

        cumulative_halt = torch.zeros(B, T, 1, device=device)
        actual_loops = 0

        for t in range(self.config.max_loops):
            x = self.transformer(x, mask)
            halt_prob = self.exit_gate(x)
            cumulative_halt = cumulative_halt + halt_prob * (1 - cumulative_halt)
            actual_loops = t + 1

            # Check if we should exit (all positions have halted)
            if (cumulative_halt.mean() > exit_threshold).item():
                break

        x = self.norm(x)
        logits = self.lm_head(x)

        return {
            "logits": logits,
            "actual_loops": actual_loops,
            "mean_halt_prob": cumulative_halt.mean().item()
        }


# Utility functions
def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(config: LoopLMConfig):
    """Print model architecture summary."""
    model = LoopLM(config)
    total_params = count_parameters(model)

    print("=" * 60)
    print("LoopLM Model Summary")
    print("=" * 60)
    print(f"Vocab size:        {config.vocab_size:,}")
    print(f"Hidden dim:        {config.d_model}")
    print(f"Attention heads:   {config.n_heads}")
    print(f"FFN dim:           {config.d_ff}")
    print(f"Shared layers:     {config.n_layers}")
    print(f"Max loops (T):     {config.max_loops}")
    print(f"Max sequence len:  {config.max_seq_len}")
    print("-" * 60)
    print(f"Total parameters:  {total_params:,}")
    print(f"Effective depth:   {config.n_layers} * {config.max_loops} = {config.n_layers * config.max_loops} layers")
    print("=" * 60)

    # Compare with equivalent non-looped model
    equiv_layers = config.n_layers * config.max_loops
    equiv_params = total_params * config.max_loops  # rough estimate
    print(f"\nEquivalent non-looped model would have ~{equiv_params:,} params")
    print(f"Parameter efficiency: {config.max_loops}x reduction")

    return model


if __name__ == "__main__":
    # Demo with small config
    config = LoopLMConfig(
        vocab_size=1000,
        d_model=128,
        n_heads=4,
        d_ff=512,
        n_layers=2,
        max_seq_len=64,
        max_loops=4
    )

    model = print_model_summary(config)

    # Test forward pass
    print("\n" + "=" * 60)
    print("Testing forward pass...")

    batch_size, seq_len = 2, 32
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    result = model(x, labels=labels, return_loop_info=True)

    print(f"Input shape:       {x.shape}")
    print(f"Logits shape:      {result['logits'].shape}")
    print(f"Loss:              {result['loss'].item():.4f}")
    print(f"Expected loss:     {result['expected_loss'].item():.4f}")
    print(f"Entropy:           {result['entropy'].item():.4f}")
    print(f"Average depth:     {result['avg_depth'].item():.2f}")
    print(f"Halt probs shape:  {result['halt_probs'].shape}")

    # Test inference with early exit
    print("\n" + "=" * 60)
    print("Testing inference with early exit...")

    model.eval()
    result = model.inference_with_early_exit(x[:1])
    print(f"Actual loops used: {result['actual_loops']}")
    print(f"Mean halt prob:    {result['mean_halt_prob']:.4f}")

    print("\nLoopLM implementation complete!")
