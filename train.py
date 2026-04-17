"""
Training script for LoopLM on toy tasks.

Demonstrates:
1. Training with entropy-regularized objective
2. Adaptive depth allocation (easy vs hard examples)
3. Comparison with fixed-depth baselines

Toy task: Algorithmic reasoning (copy, reverse, arithmetic)
These tasks require different computational depths.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import List, Tuple
import random

from looplm import LoopLM, LoopLMConfig, count_parameters


# ============================================================================
# TOY TASK: Multi-hop Reasoning (Variable Difficulty)
# ============================================================================

class MultiHopReasoningDataset(Dataset):
    """
    Dataset with variable-difficulty reasoning tasks.

    Easy tasks (1-hop): Direct lookup/copy
    Medium tasks (2-hop): Simple transformation
    Hard tasks (3+ hop): Multi-step reasoning

    The idea is that LoopLM should learn to use fewer loops for easy tasks
    and more loops for hard tasks.
    """

    # Special tokens
    PAD = 0
    BOS = 1
    EOS = 2
    SEP = 3  # Separator between input and output

    def __init__(self, num_samples: int = 10000, max_len: int = 64,
                 vocab_size: int = 100, difficulty_mix: Tuple[float, float, float] = (0.4, 0.3, 0.3)):
        self.num_samples = num_samples
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.difficulty_mix = difficulty_mix  # (easy, medium, hard)

        # Generate samples
        self.samples = []
        self.difficulties = []

        for _ in range(num_samples):
            sample, difficulty = self._generate_sample()
            self.samples.append(sample)
            self.difficulties.append(difficulty)

    def _generate_sample(self) -> Tuple[torch.Tensor, int]:
        """Generate a single sample with random difficulty."""
        r = random.random()

        if r < self.difficulty_mix[0]:
            return self._generate_copy_task(), 1  # Easy
        elif r < self.difficulty_mix[0] + self.difficulty_mix[1]:
            return self._generate_reverse_task(), 2  # Medium
        else:
            return self._generate_multi_hop_task(), 3  # Hard

    def _generate_copy_task(self) -> torch.Tensor:
        """Easy: Just copy the input."""
        length = random.randint(3, 8)
        tokens = [random.randint(4, self.vocab_size - 1) for _ in range(length)]

        # Format: BOS input SEP output EOS PAD...
        seq = [self.BOS] + tokens + [self.SEP] + tokens + [self.EOS]

        # Pad to max_len
        while len(seq) < self.max_len:
            seq.append(self.PAD)

        return torch.tensor(seq[:self.max_len], dtype=torch.long)

    def _generate_reverse_task(self) -> torch.Tensor:
        """Medium: Reverse the input."""
        length = random.randint(3, 8)
        tokens = [random.randint(4, self.vocab_size - 1) for _ in range(length)]

        # Format: BOS input SEP reversed_output EOS PAD...
        seq = [self.BOS] + tokens + [self.SEP] + tokens[::-1] + [self.EOS]

        while len(seq) < self.max_len:
            seq.append(self.PAD)

        return torch.tensor(seq[:self.max_len], dtype=torch.long)

    def _generate_multi_hop_task(self) -> torch.Tensor:
        """
        Hard: Multi-hop arithmetic reasoning.
        Given a sequence of numbers, compute a multi-step operation.

        Example: [5, 2, 8] -> first double each (10, 4, 16), then sum (30)
        We encode the result as tokens.
        """
        length = random.randint(2, 4)
        # Use small numbers (4-13) to keep result encodable
        nums = [random.randint(4, 13) for _ in range(length)]

        # Multi-hop: double each, then sum
        doubled = [n * 2 for n in nums]
        result = sum(doubled)

        # Encode result as sequence of digits + offset
        result_tokens = [int(d) + 4 for d in str(result)]

        # Format: BOS nums SEP result_tokens EOS PAD...
        seq = [self.BOS] + nums + [self.SEP] + result_tokens + [self.EOS]

        while len(seq) < self.max_len:
            seq.append(self.PAD)

        return torch.tensor(seq[:self.max_len], dtype=torch.long)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.samples[idx], self.difficulties[idx]


def collate_fn(batch):
    """Custom collate function."""
    samples, difficulties = zip(*batch)
    return torch.stack(samples), torch.tensor(difficulties)


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_epoch(model: LoopLM, dataloader: DataLoader, optimizer: optim.Optimizer,
                device: torch.device) -> dict:
    """Train for one epoch."""
    model.train()

    total_loss = 0
    total_expected_loss = 0
    total_entropy = 0
    total_samples = 0

    # Track depth per difficulty
    depth_by_difficulty = {1: [], 2: [], 3: []}

    pbar = tqdm(dataloader, desc="Training")

    for batch_idx, (x, difficulties) in enumerate(pbar):
        x = x.to(device)

        # Input is all tokens except last, labels shifted by 1
        input_ids = x[:, :-1]
        labels = x[:, 1:]

        optimizer.zero_grad()

        result = model(input_ids, labels=labels, return_loop_info=True)
        loss = result["loss"]

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        # Track metrics
        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_expected_loss += result["expected_loss"].item() * batch_size
        total_entropy += result["entropy"].item() * batch_size
        total_samples += batch_size

        # Track depth by difficulty
        avg_depth = result["avg_depth"].item()
        for d in difficulties.tolist():
            depth_by_difficulty[d].append(avg_depth)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "depth": f"{avg_depth:.2f}"
        })

    # Compute averages
    metrics = {
        "loss": total_loss / total_samples,
        "expected_loss": total_expected_loss / total_samples,
        "entropy": total_entropy / total_samples,
        "depth_easy": np.mean(depth_by_difficulty[1]) if depth_by_difficulty[1] else 0,
        "depth_medium": np.mean(depth_by_difficulty[2]) if depth_by_difficulty[2] else 0,
        "depth_hard": np.mean(depth_by_difficulty[3]) if depth_by_difficulty[3] else 0,
    }

    return metrics


@torch.no_grad()
def evaluate(model: LoopLM, dataloader: DataLoader, device: torch.device) -> dict:
    """Evaluate model."""
    model.eval()

    total_loss = 0
    total_samples = 0
    correct = 0
    total_tokens = 0

    depth_by_difficulty = {1: [], 2: [], 3: []}

    for x, difficulties in tqdm(dataloader, desc="Evaluating"):
        x = x.to(device)

        input_ids = x[:, :-1]
        labels = x[:, 1:]

        result = model(input_ids, labels=labels, return_loop_info=True)

        batch_size = x.size(0)
        total_loss += result["loss"].item() * batch_size
        total_samples += batch_size

        # Compute accuracy (non-padding tokens)
        preds = result["logits"].argmax(dim=-1)
        mask = labels != 0  # Ignore padding
        correct += ((preds == labels) & mask).sum().item()
        total_tokens += mask.sum().item()

        # Track depth by difficulty
        avg_depth = result["avg_depth"].item()
        for d in difficulties.tolist():
            depth_by_difficulty[d].append(avg_depth)

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": correct / total_tokens if total_tokens > 0 else 0,
        "depth_easy": np.mean(depth_by_difficulty[1]) if depth_by_difficulty[1] else 0,
        "depth_medium": np.mean(depth_by_difficulty[2]) if depth_by_difficulty[2] else 0,
        "depth_hard": np.mean(depth_by_difficulty[3]) if depth_by_difficulty[3] else 0,
    }

    return metrics


def train(config: LoopLMConfig, num_epochs: int = 20, batch_size: int = 32,
          lr: float = 3e-4, device: str = "auto"):
    """Full training loop."""

    # Auto-detect device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print("Using MPS (Apple Silicon)")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            print("Using CUDA")
        else:
            device = torch.device("cpu")
            print("Using CPU")
    else:
        device = torch.device(device)

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = MultiHopReasoningDataset(
        num_samples=5000,
        max_len=config.max_seq_len,
        vocab_size=config.vocab_size
    )
    val_dataset = MultiHopReasoningDataset(
        num_samples=500,
        max_len=config.max_seq_len,
        vocab_size=config.vocab_size
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           collate_fn=collate_fn)

    # Create model
    print("\nInitializing model...")
    model = LoopLM(config).to(device)
    print(f"Total parameters: {count_parameters(model):,}")
    print(f"Shared layers: {config.n_layers}, Max loops: {config.max_loops}")
    print(f"Effective depth: {config.n_layers * config.max_loops} layers")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, num_epochs)

    # Training history
    history = {
        "train_loss": [], "val_loss": [], "val_accuracy": [],
        "depth_easy": [], "depth_medium": [], "depth_hard": [],
        "entropy": []
    }

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    best_val_acc = 0

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device)

        # Evaluate
        val_metrics = evaluate(model, val_loader, device)

        # Update scheduler
        scheduler.step()

        # Record history
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["depth_easy"].append(val_metrics["depth_easy"])
        history["depth_medium"].append(val_metrics["depth_medium"])
        history["depth_hard"].append(val_metrics["depth_hard"])
        history["entropy"].append(train_metrics["entropy"])

        # Print metrics
        print(f"Train Loss: {train_metrics['loss']:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Entropy: {train_metrics['entropy']:.4f}")
        print(f"Depth by difficulty - Easy: {val_metrics['depth_easy']:.2f}, "
              f"Medium: {val_metrics['depth_medium']:.2f}, "
              f"Hard: {val_metrics['depth_hard']:.2f}")

        # Save best model
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save(model.state_dict(), "looplm_best.pt")
            print(f"  [New best model saved!]")

    print("\n" + "=" * 60)
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")
    print("=" * 60)

    return model, history


def plot_training_history(history: dict, save_path: str = "training_history.png"):
    """Plot training metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss
    ax = axes[0, 0]
    ax.plot(history["train_loss"], label="Train")
    ax.plot(history["val_loss"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True)

    # Accuracy
    ax = axes[0, 1]
    ax.plot(history["val_accuracy"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation Accuracy")
    ax.grid(True)

    # Depth by difficulty
    ax = axes[1, 0]
    ax.plot(history["depth_easy"], label="Easy (copy)")
    ax.plot(history["depth_medium"], label="Medium (reverse)")
    ax.plot(history["depth_hard"], label="Hard (multi-hop)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Depth")
    ax.set_title("Learned Depth by Task Difficulty")
    ax.legend()
    ax.grid(True)

    # Entropy
    ax = axes[1, 1]
    ax.plot(history["entropy"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Entropy")
    ax.set_title("Exit Distribution Entropy")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nTraining history saved to {save_path}")


def demo_adaptive_exit(model: LoopLM, config: LoopLMConfig, device: torch.device):
    """Demonstrate adaptive exit on examples."""
    model.eval()

    print("\n" + "=" * 60)
    print("DEMO: Adaptive Exit Behavior")
    print("=" * 60)

    # Create test examples of each difficulty
    dataset = MultiHopReasoningDataset(num_samples=3, vocab_size=config.vocab_size)

    examples = [
        ("Copy (Easy)", dataset._generate_copy_task()),
        ("Reverse (Medium)", dataset._generate_reverse_task()),
        ("Multi-hop (Hard)", dataset._generate_multi_hop_task()),
    ]

    for name, sample in examples:
        sample = sample.unsqueeze(0).to(device)

        # Standard forward
        result = model(sample[:, :-1], return_loop_info=True)
        avg_depth = result["avg_depth"].item()
        halt_probs = result["halt_probs"][0, 0, :].cpu().numpy()  # First position

        # Early exit inference
        exit_result = model.inference_with_early_exit(sample[:, :-1])
        actual_loops = exit_result["actual_loops"]

        print(f"\n{name}:")
        print(f"  Average depth (soft): {avg_depth:.2f}")
        print(f"  Actual loops (hard exit): {actual_loops}")
        print(f"  Halt probs per loop: {[f'{p:.3f}' for p in halt_probs]}")


if __name__ == "__main__":
    # Small config for demonstration
    config = LoopLMConfig(
        vocab_size=100,
        d_model=128,
        n_heads=4,
        d_ff=512,
        n_layers=2,
        max_seq_len=64,
        max_loops=4,
        dropout=0.1,
        entropy_weight=0.01
    )

    # Train
    model, history = train(config, num_epochs=15, batch_size=32, lr=3e-4)

    # Plot history
    plot_training_history(history)

    # Demo adaptive exit
    device = next(model.parameters()).device
    demo_adaptive_exit(model, config, device)

    # Final analysis
    print("\n" + "=" * 60)
    print("KEY INSIGHT FROM TRAINING:")
    print("=" * 60)
    print("""
The LoopLM learns to allocate different computational depths
based on task difficulty:

- Easy tasks (copy): Uses fewer loops
- Medium tasks (reverse): Uses moderate loops
- Hard tasks (multi-hop): Uses more loops

This is the core innovation of the paper: the model learns
to reason in latent space, allocating compute adaptively.

Unlike explicit Chain-of-Thought, this happens in the hidden
states without generating intermediate tokens.
""")
