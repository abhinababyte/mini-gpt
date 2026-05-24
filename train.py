import torch
import pickle
from model import MiniGPTLanguageModel, block_size

# Hyperparameters for training
batch_size = 32 # How many independent sequences will we process in parallel?
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
eval_iters = 200

device = 'cpu' # We know user has no NVIDIA GPU, so force CPU
print(f"Using device: {device}")

# Load the data
print("Loading data...")
train_data = torch.load('train.pt')
val_data = torch.load('val.pt')
with open('meta.pkl', 'rb') as f:
    meta = pickle.load(f)
vocab_size = meta['vocab_size']

# Data loading function
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

print(f"Instantiating model with vocab_size={vocab_size}...")
model = MiniGPTLanguageModel(vocab_size)
model = model.to(device)

# Print the number of parameters in the model
print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

# Create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("Starting training loop...")
for iter in range(max_iters):

    # Every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss(model)
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Save the model
print("Training complete. Saving model weights to model.pth...")
torch.save(model.state_dict(), 'model.pth')
print("Saved successfully.")
