import torch
import torch.nn as nn
from torch.nn import functional as F

#setting the hyperparamters
block_size = 8 #prev tokens able to look at before pred next token
batch_size = 32
max_iter = 3000
eval_interval = 300
learning_rate = 1e-2
eval_iter = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1300)

#reading the text
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

#unique chars in text
chars = sorted(list(set(text)))
#determines size of possible vocab found
vocab_size = len(chars)

#maps chars to int
stoi = {ch:i for ch,i in enumerate(chars)}
itos = {i:ch for ch,i in enumerate(chars)}
encode = lambda t : [stoi[i] for i in t]
decode = lambda s : "".join([itos[i] for i in s])

#train test split
data = torch.tensor(encode(text), dtype = torch.long)
#first 90% train, rest val
n = int(0.9 * len(data))
train = data[:n]
val = data[n:]

#load data and make batches
def get_batch(split):
    data = train if split == "train" else val
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device) , y.to(device) 
    return x, y

@torch.no_grad() #see this

def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        loss = torch.zeros(eval_iter)
        for i in range(eval_iter):
            X, Y = get_batch(split)
            logits, los = model(X, Y)
            loss[i] = los.item()
        out[split] = loss.mean()
    model.train()
    return out

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab):
        pass
