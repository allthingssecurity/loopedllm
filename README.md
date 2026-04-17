# LoopLM: Looped Language Model

A minimal PyTorch implementation of **Looped Language Models** based on the paper:

> **"Scaling Latent Reasoning via Looped Language Models"** (arXiv:2510.25741)  
> Rui-Jie Zhu et al. (ByteDance, Yoshua Bengio)

## Key Innovation

Instead of stacking L distinct transformer layers, LoopLM **reuses the same transformer block T times** with an **adaptive exit gate** that learns when to stop iterating.

```
Standard Transformer:  Layer1 → Layer2 → Layer3 → ... → LayerN
LoopLM:               [SharedBlock] → [SharedBlock] → ... → EXIT
                           ↑              ↑
                      Loop 1          Loop T (adaptive)
```

## Features

- **Parameter-shared iteration**: Same transformer block applied T times
- **Adaptive exit gating**: Learns when to stop based on input difficulty  
- **Entropy-regularized training**: Prevents collapse to fixed depth
- **Latent reasoning**: Reasoning in hidden states, not explicit CoT tokens

## Results

Training on 5000 Reddit jokes:

| Metric | Start | End |
|--------|-------|-----|
| Train Loss | 0.82 | 0.07 |
| **Avg Depth** | **2.45** | **3.93** |

The model learned to increase computation depth from 2.45 → 3.93 loops (out of 6 max)!

## Files

| File | Description |
|------|-------------|
| `looplm.py` | Core LoopLM architecture with adaptive exit gate |
| `train.py` | Training on algorithmic reasoning tasks |
| `train_jokes.py` | Training on HuggingFace jokes dataset |
| `inference.py` | Run inference on trained model |
| `test_tiny.py` | Quick memory/sanity check |

## Quick Start

```bash
# Setup
bash setup.sh
source venv/bin/activate

# Test model
python test_tiny.py

# Train on jokes
python train_jokes.py

# Run inference
python inference.py
```

## Architecture

```python
config = LoopLMConfig(
    vocab_size=147,
    d_model=256,
    n_heads=8,
    d_ff=1024,
    n_layers=4,      # Layers in shared block
    max_loops=6,     # Maximum recurrent iterations
    entropy_weight=0.01
)
# Effective depth: 4 layers × 6 loops = 24 equivalent layers
# But only 4.25M parameters (not 24 layers worth)
```

## How Adaptive Exit Works

```python
for t in range(max_loops):
    x = transformer(x)           # Apply shared block
    halt_prob = exit_gate(x)     # Learn P(stop here)
    
    if halt_prob > threshold:    # During inference
        break                    # Early exit!
```

The exit gate is trained with entropy regularization to explore different depths rather than collapsing to always using max or min loops.

## Sample Generations

```
Why did the chicken cross the road? To get to the other side
What do you call a shy sponge? Aloofa
How many Saiyans does it take to screw in a light bulb?
```

## References

- Paper: [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)
- Official models: [HuggingFace ByteDance/Ouro](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking)

## License

MIT
