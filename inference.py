"""
Inference script - can run while training continues in background.
Loads the latest checkpoint and generates jokes.
"""

import torch
import os

from looplm import LoopLM, LoopLMConfig


class CharTokenizer:
    """Simple character-level tokenizer."""
    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3

    def __init__(self, char2idx=None, idx2char=None):
        if char2idx and idx2char:
            self.char2idx = char2idx
            self.idx2char = idx2char
        else:
            self.char2idx = {'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<UNK>': 3}
            self.idx2char = {0: '<PAD>', 1: '<BOS>', 2: '<EOS>', 3: '<UNK>'}

    def encode(self, text, add_special=True):
        tokens = []
        if add_special:
            tokens.append(self.BOS)
        for char in text:
            tokens.append(self.char2idx.get(char, self.UNK))
        return tokens

    def decode(self, tokens, skip_special=True):
        chars = []
        for t in tokens:
            if skip_special and t in [self.PAD, self.BOS, self.EOS]:
                continue
            chars.append(self.idx2char.get(t, '?'))
        return ''.join(chars)

    @property
    def vocab_size(self):
        return len(self.char2idx)


@torch.no_grad()
def generate(model, tokenizer, prompt, max_len=200, temperature=0.8, device="cpu"):
    """Generate text from prompt."""
    model.eval()

    tokens = tokenizer.encode(prompt, add_special=True)
    input_ids = torch.tensor([tokens], dtype=torch.long).to(device)

    for _ in range(max_len):
        result = model(input_ids)
        logits = result["logits"][:, -1, :] / temperature

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        if next_token.item() == tokenizer.EOS:
            break

        input_ids = torch.cat([input_ids, next_token], dim=1)

    return tokenizer.decode(input_ids[0].tolist())


def main():
    # Check if checkpoint exists
    checkpoint_path = "looplm_jokes.pt"
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}")
        print("Training may still be in progress...")
        return

    print("Loading model...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Rebuild config
    config = checkpoint["config"]
    print(f"Model config: d_model={config.d_model}, layers={config.n_layers}, loops={config.max_loops}")
    print(f"Effective depth: {config.n_layers * config.max_loops}")

    # Rebuild tokenizer
    tokenizer = CharTokenizer(
        checkpoint["tokenizer_char2idx"],
        {int(k): v for k, v in checkpoint["tokenizer_idx2char"].items()}
    )
    print(f"Vocab size: {tokenizer.vocab_size}")

    # Create and load model
    model = LoopLM(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    model = model.to(device)
    model.eval()

    # Generate jokes
    print("\n" + "=" * 60)
    print("JOKE GENERATION")
    print("=" * 60)

    prompts = [
        "Why did the",
        "What do you call a",
        "How many programmers",
        "A man walks into a bar",
        "Why don't scientists",
        "What's the difference between",
        "I told my wife",
        "Why did the chicken",
    ]

    for prompt in prompts:
        result = generate(model, tokenizer, prompt, max_len=150, temperature=0.7, device=device)
        print(f"\n{result}")

    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            prompt = input("\nYour prompt: ").strip()
            if prompt.lower() == 'quit':
                break
            if not prompt:
                continue
            result = generate(model, tokenizer, prompt, max_len=150, temperature=0.7, device=device)
            print(f"\n{result}")
        except (KeyboardInterrupt, EOFError):
            break

    print("\nDone!")


if __name__ == "__main__":
    main()
