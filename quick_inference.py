"""
Quick inference from training process - saves checkpoint mid-training.
"""

import torch
from looplm import LoopLM, LoopLMConfig
from train_jokes import CharTokenizer, download_jokes_dataset, JokesDataset

# Config matching the running training
config = LoopLMConfig(
    vocab_size=147,  # Will be overwritten
    d_model=256,
    n_heads=8,
    d_ff=1024,
    n_layers=4,
    max_seq_len=256,
    max_loops=6,
    dropout=0.1,
    entropy_weight=0.01
)

# Device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# Load jokes to rebuild tokenizer
print("Loading jokes to rebuild tokenizer...")
jokes = download_jokes_dataset(max_jokes=5000)

tokenizer = CharTokenizer()
tokenizer.fit(jokes)
config.vocab_size = tokenizer.vocab_size
print(f"Vocab size: {config.vocab_size}")

# Create fresh model
print("Creating model...")
model = LoopLM(config).to(device)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Try to load checkpoint if exists
checkpoint_path = "looplm_jokes.pt"
try:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    # Check if it's the new model (d_model=256)
    if checkpoint["config"].d_model == 256:
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded checkpoint from current training!")
    else:
        print("Checkpoint is from old training (smaller model)")
        print("Using randomly initialized model for now...")
except Exception as e:
    print(f"No compatible checkpoint: {e}")
    print("Using randomly initialized model...")

model.eval()

# Generate
@torch.no_grad()
def generate(prompt, max_len=150, temperature=0.7):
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

print("\n" + "=" * 60)
print("GENERATING (model may be untrained/partially trained)")
print("=" * 60)

prompts = [
    "Why did the",
    "What do you call a",
    "A man walks into",
]

for p in prompts:
    print(f"\n{generate(p)}")
