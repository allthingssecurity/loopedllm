"""
Train LoopLM on a jokes dataset.

The model learns to complete jokes - the adaptive depth mechanism
should learn to use more compute for complex punchlines.
"""

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from datasets import load_dataset

from looplm import LoopLM, LoopLMConfig, count_parameters


# Simple tokenizer (character-level for simplicity)
class CharTokenizer:
    """Simple character-level tokenizer."""

    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3

    def __init__(self):
        self.char2idx = {'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2char = {0: '<PAD>', 1: '<BOS>', 2: '<EOS>', 3: '<UNK>'}
        self.next_idx = 4

    def fit(self, texts):
        """Build vocabulary from texts."""
        for text in texts:
            for char in text:
                if char not in self.char2idx:
                    self.char2idx[char] = self.next_idx
                    self.idx2char[self.next_idx] = char
                    self.next_idx += 1
        return self

    def encode(self, text, max_len=None, add_special=True):
        """Encode text to token ids."""
        tokens = []
        if add_special:
            tokens.append(self.BOS)

        for char in text:
            tokens.append(self.char2idx.get(char, self.UNK))

        if add_special:
            tokens.append(self.EOS)

        if max_len:
            if len(tokens) < max_len:
                tokens.extend([self.PAD] * (max_len - len(tokens)))
            else:
                tokens = tokens[:max_len]

        return tokens

    def decode(self, tokens, skip_special=True):
        """Decode token ids to text."""
        chars = []
        for t in tokens:
            if skip_special and t in [self.PAD, self.BOS, self.EOS]:
                continue
            chars.append(self.idx2char.get(t, '<UNK>'))
        return ''.join(chars)

    @property
    def vocab_size(self):
        return self.next_idx


class JokesDataset(Dataset):
    """Dataset of short jokes."""

    def __init__(self, jokes: list, tokenizer: CharTokenizer, max_len: int = 256):
        self.jokes = jokes
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Pre-tokenize
        self.encoded = [
            torch.tensor(tokenizer.encode(joke, max_len=max_len), dtype=torch.long)
            for joke in jokes
        ]

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, idx):
        return self.encoded[idx]


def get_sample_jokes():
    """Return sample short jokes for training."""
    return [
        "Why don't scientists trust atoms? Because they make up everything!",
        "I told my wife she was drawing her eyebrows too high. She looked surprised.",
        "Why did the scarecrow win an award? He was outstanding in his field.",
        "I'm reading a book about anti-gravity. It's impossible to put down!",
        "Why don't eggs tell jokes? They'd crack each other up.",
        "What do you call a fake noodle? An impasta.",
        "Why did the bicycle fall over? Because it was two-tired.",
        "What do you call a bear with no teeth? A gummy bear.",
        "Why can't you give Elsa a balloon? Because she will let it go.",
        "What do you call a fish without eyes? A fsh.",
        "Why did the coffee file a police report? It got mugged.",
        "What do you call a snowman with a six-pack? An abdominal snowman.",
        "Why don't skeletons fight each other? They don't have the guts.",
        "What did the ocean say to the beach? Nothing, it just waved.",
        "Why do cows wear bells? Because their horns don't work.",
        "What do you call a dog that does magic tricks? A labracadabrador.",
        "Why did the math book look so sad? Because it had too many problems.",
        "What do you call a sleeping dinosaur? A dino-snore.",
        "Why don't programmers like nature? It has too many bugs.",
        "What's orange and sounds like a parrot? A carrot.",
        "Why did the golfer bring two pairs of pants? In case he got a hole in one.",
        "What do you call a lazy kangaroo? A pouch potato.",
        "Why did the tomato turn red? Because it saw the salad dressing.",
        "What do you call a pig that does karate? A pork chop.",
        "Why don't scientists trust stairs? Because they're always up to something.",
        "What do you call a bear that's stuck in the rain? A drizzly bear.",
        "Why did the cookie go to the doctor? Because it was feeling crummy.",
        "What do you get when you cross a snowman and a vampire? Frostbite.",
        "Why did the banana go to the doctor? Because it wasn't peeling well.",
        "What do you call a cow with no legs? Ground beef.",
        "Why don't oysters donate to charity? Because they're shellfish.",
        "What did the grape do when it got stepped on? It let out a little wine.",
        "Why did the chicken join a band? Because it had the drumsticks.",
        "What do you call a boomerang that doesn't come back? A stick.",
        "Why did the picture go to jail? Because it was framed.",
        "What do you call a can opener that doesn't work? A can't opener.",
        "Why did the music teacher go to jail? Because she got into treble.",
        "What do you call a deer with no eyes? No idea.",
        "Why did the stadium get hot after the game? All the fans left.",
        "What do you call a belt made of watches? A waist of time.",
        "Why did the computer go to the doctor? Because it had a virus.",
        "What do you call a fish that wears a crown? A king fish.",
        "Why did the tree go to the dentist? To get a root canal.",
        "What do you call a dinosaur that crashes their car? Tyrannosaurus Wrecks.",
        "Why don't calendars ever get invited to parties? Because they always have dates.",
        "What do you call a pig that knows karate? Pork chop.",
        "Why did the gym close down? It just didn't work out.",
        "What do you call a sleeping bull? A bulldozer.",
        "Why was the math worksheet sad? It had too many problems.",
        "What do you call two birds in love? Tweet hearts.",
    ]


def download_jokes_dataset(max_jokes: int = 500) -> list:
    """Download jokes from HuggingFace."""
    print("Loading jokes from HuggingFace (SocialGrep/one-million-reddit-jokes)...")
    try:
        # Load short jokes dataset from HuggingFace
        ds = load_dataset("SocialGrep/one-million-reddit-jokes", split="train", streaming=True)

        jokes = []
        for item in ds:
            # Get joke text (title + selftext for reddit jokes)
            title = item.get("title", "")
            body = item.get("selftext", "")

            # Combine title and body
            if body and body.strip() and body.strip() != "[removed]":
                joke = f"{title} {body}".strip()
            else:
                joke = title.strip()

            # Filter: keep short jokes (good for training)
            if 20 < len(joke) < 300:
                jokes.append(joke)

            if len(jokes) >= max_jokes:
                break

        print(f"Loaded {len(jokes)} jokes from HuggingFace")
        return jokes

    except Exception as e:
        print(f"Failed to load from HuggingFace: {e}")
        print("Falling back to sample jokes...")
        jokes = get_sample_jokes()
        multiplier = max(1, max_jokes // len(jokes))
        return (jokes * multiplier)[:max_jokes]


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_samples = 0
    total_depth = 0

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        batch = batch.to(device)

        input_ids = batch[:, :-1]
        labels = batch[:, 1:]

        optimizer.zero_grad()
        result = model(input_ids, labels=labels, return_loop_info=True)
        loss = result["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        batch_size = batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        total_depth += result["avg_depth"].item() * batch_size

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "depth": f"{result['avg_depth'].item():.2f}"})

    return {
        "loss": total_loss / total_samples,
        "avg_depth": total_depth / total_samples
    }


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    total_samples = 0

    for batch in dataloader:
        batch = batch.to(device)
        input_ids = batch[:, :-1]
        labels = batch[:, 1:]

        result = model(input_ids, labels=labels)
        total_loss += result["loss"].item() * batch.size(0)
        total_samples += batch.size(0)

    return {"loss": total_loss / total_samples}


@torch.no_grad()
def generate_joke(model, tokenizer, prompt: str, max_len: int = 150,
                  temperature: float = 0.8, device: str = "cpu"):
    """Generate a joke completion."""
    model.eval()

    tokens = tokenizer.encode(prompt, add_special=True)
    # Remove EOS since we're generating
    tokens = tokens[:-1]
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
    # Config - larger for better learning
    config = LoopLMConfig(
        vocab_size=256,       # Will be set after tokenizer
        d_model=256,          # Larger hidden dim
        n_heads=8,
        d_ff=1024,
        n_layers=4,           # More shared layers
        max_seq_len=256,
        max_loops=6,          # More recurrent loops
        dropout=0.1,
        entropy_weight=0.01
    )

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Load jokes
    print("\nLoading jokes dataset...")
    jokes = download_jokes_dataset(max_jokes=5000)
    print(f"Loaded {len(jokes)} jokes")

    # Create tokenizer
    tokenizer = CharTokenizer()
    tokenizer.fit(jokes)
    config.vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {config.vocab_size}")

    # Create dataset
    dataset = JokesDataset(jokes, tokenizer, max_len=config.max_seq_len)

    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    # Create model
    print("\nInitializing LoopLM...")
    model = LoopLM(config).to(device)
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Effective depth: {config.n_layers} layers × {config.max_loops} loops = {config.n_layers * config.max_loops}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    # Training
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50)

    num_epochs = 50
    history = {"train_loss": [], "val_loss": [], "avg_depth": []}

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["avg_depth"].append(train_metrics["avg_depth"])

        print(f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}, Avg Depth: {train_metrics['avg_depth']:.2f}")

        # Generate sample every 10 epochs
        if (epoch + 1) % 10 == 0:
            print("\nSample generation:")
            prompts = ["Why did the", "What do you call"]
            for prompt in prompts:
                generated = generate_joke(model, tokenizer, prompt, device=device)
                print(f"  '{prompt}...' -> {generated}")

    # Save model
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "tokenizer_char2idx": tokenizer.char2idx,
        "tokenizer_idx2char": tokenizer.idx2char
    }, "looplm_jokes.pt")
    print("\nModel saved to looplm_jokes.pt")

    # Plot training
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history["avg_depth"])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Average Depth")
    axes[1].set_title("Learned Computation Depth")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("jokes_training.png", dpi=150)
    print("Training plot saved to jokes_training.png")

    # Final generation
    print("\n" + "=" * 50)
    print("FINAL JOKE GENERATION")
    print("=" * 50)

    test_prompts = [
        "Why don't scientists",
        "What do you call a",
        "Why did the chicken",
        "What's the difference between"
    ]

    for prompt in test_prompts:
        result = generate_joke(model, tokenizer, prompt, device=device)
        print(f"\n{result}")


if __name__ == "__main__":
    main()
