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
    def __init__(self, vocab_size):
        super().__init__()
        #each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forwardPass(self, idx, targets = None):
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            prob = F.softmax(logits, dim = 1)
            idx_next = torch.multinomial(prob, num_samples = 1)
            idx = torch.cat((idx, idx_next), dim = 1)
        return idx
    
model = BigramLanguageModel(vocab_size)
m = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate)

for i in range(max_iter):
    #eval loss on train and val every once in a while
    if i % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {i}: train loss {losses['train]']}, val loss {losses['val']}")
    xb, yb = get_batch('train') #sampling data in batches
    #eval loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none = True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype = torch.long, device = device)
print(decode(m.generate(context, max_new_tokens = 500)[0].tolist()))
