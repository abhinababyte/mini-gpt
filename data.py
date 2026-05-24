import os
import requests
import torch
import pickle

# Configuration
data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
data_path = 'input.txt'

def prepare_data():
    # 1. Download the dataset if we don't have it
    if not os.path.exists(data_path):
        print(f"Downloading Tiny Shakespeare dataset from {data_url}...")
        response = requests.get(data_url)
        with open(data_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print("Download complete.")

    # 2. Read the dataset
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Length of dataset in characters: {len(text)}")

    # 3. Create the Vocabulary (all unique characters that occur in this text)
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"Vocabulary size: {vocab_size}")
    print(f"Vocabulary: {''.join(chars)}")

    # 4. Create mapping from characters to integers (encoding) and vice versa (decoding)
    stoi = { ch:i for i,ch in enumerate(chars) }
    itos = { i:ch for i,ch in enumerate(chars) }
    
    def encode(s):
        return [stoi[c] for c in s]
    
    def decode(l):
        return ''.join([itos[i] for i in l])

    # 5. Encode the entire dataset into a PyTorch tensor
    print("Encoding the entire dataset into a PyTorch Tensor...")
    data = torch.tensor(encode(text), dtype=torch.long)
    print(f"Data tensor shape: {data.shape}")

    # 6. Split into train and validation sets (90% train, 10% val)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"Train data size: {len(train_data)}")
    print(f"Validation data size: {len(val_data)}")

    # 7. Save the tensors and metadata to disk
    torch.save(train_data, 'train.pt')
    torch.save(val_data, 'val.pt')
    
    meta = {
        'vocab_size': vocab_size,
        'itos': itos,
        'stoi': stoi,
    }
    with open('meta.pkl', 'wb') as f:
        pickle.dump(meta, f)
    print("Data preparation complete. Saved train.pt, val.pt, and meta.pkl.")

if __name__ == '__main__':
    prepare_data()
