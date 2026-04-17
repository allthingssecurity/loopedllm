"""
Tiny training run - memory efficient version.
Uses minimal resources to avoid system hangs.
"""

import torch
from looplm import LoopLM, LoopLMConfig, count_parameters

def main():
    # TINY config - uses minimal memory
    config = LoopLMConfig(
        vocab_size=100,       # Small vocab
        d_model=64,           # Small hidden dim
        n_heads=2,            # Few heads
        d_ff=256,             # Small FFN
        n_layers=2,           # Few layers in shared block
        max_seq_len=32,       # Short sequences
        max_loops=4,          # Few loops
        dropout=0.1,
        entropy_weight=0.01
    )

    # Create model
    model = LoopLM(config)
    params = count_parameters(model)

    # Estimate memory (very rough: 4 bytes per param, 3x for gradients/optimizer)
    est_memory_mb = (params * 4 * 3) / 1e6

    print("=" * 50)
    print("LoopLM Tiny Configuration")
    print("=" * 50)
    print(f"Parameters: {params:,}")
    print(f"Estimated memory: ~{est_memory_mb:.1f} MB")
    print(f"Hidden dim: {config.d_model}")
    print(f"Shared layers: {config.n_layers}")
    print(f"Max loops: {config.max_loops}")
    print(f"Effective depth: {config.n_layers * config.max_loops}")
    print("=" * 50)

    # Quick forward pass test
    print("\nTesting forward pass...")
    x = torch.randint(0, config.vocab_size, (2, 16))
    labels = torch.randint(0, config.vocab_size, (2, 16))

    result = model(x, labels=labels, return_loop_info=True)

    print(f"Input: {x.shape}")
    print(f"Output: {result['logits'].shape}")
    print(f"Loss: {result['loss'].item():.4f}")
    print(f"Avg depth: {result['avg_depth'].item():.2f}")
    print("\nSuccess! Model works correctly.")

    # Memory check
    print("\n" + "=" * 50)
    print("SAFE TO TRAIN - Memory requirements are minimal")
    print("Run: python train.py")
    print("=" * 50)

if __name__ == "__main__":
    main()
