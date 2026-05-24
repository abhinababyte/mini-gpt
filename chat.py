import torch
import pickle
from model import MiniGPTLanguageModel

device = 'cpu'

# Load meta for encoding/decoding
print("Loading vocabulary...")
with open('meta.pkl', 'rb') as f:
    meta = pickle.load(f)
vocab_size = meta['vocab_size']
stoi = meta['stoi']
itos = meta['itos']

def encode(s):
    return [stoi.get(c, stoi[' ']) for c in s] # fallback to space if unknown character

def decode(l):
    return ''.join([itos.get(i, '') for i in l])

print("Loading model...")
model = MiniGPTLanguageModel(vocab_size)
model.load_state_dict(torch.load('model.pth', map_location=device))
model = model.to(device)
model.eval() # Set to evaluation mode
print("Model loaded and ready!")
print("=========================================")
print("Mini-GPT Chat Interface")
print("Type a prompt and press Enter. The model will continue your text.")
print("Type 'quit' to exit.")
print("=========================================")

while True:
    prompt = input("\nYou: ")
    if prompt.lower().strip() == 'quit':
        break
    
    # Encode prompt
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    
    # Generate 200 new tokens
    generated_indices = model.generate(context, max_new_tokens=200)[0].tolist()
    
    # The generated output includes the prompt, so we decode the whole thing
    response = decode(generated_indices)
    
    print("\nMini-GPT:")
    print(response)
