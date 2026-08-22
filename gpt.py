import torch
import torch.nn as nn
from torch.nn import functional as F

#setting the hyperparamters
block_size = 256 #prev tokens able to look at before pred next token
batch_size = 64
max_iter = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iter = 200
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1300)
n_embed = 384
n_head = 6
n_layer = 6
dropout = 0.2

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

class Head(nn.Module):
    """one (small) attention mech that allows looking at prev tokens and decide relevent ones"""
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias = False)
        self.query = nn.Linear(n_embed, head_size, bias = False)
        self.value = nn.Linear(n_embed, head_size, bias = False)
        self.reg_buffer('trill', torch.trill(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forwardPass(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        #computing attention scores
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.trill[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim = -1)
        wei = self.dropout(wei)
        #weighted aggregates
        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):
    """multiple attention mech that allows looking at prev tokens and decide relevent ones"""
    def __init__(self, head_size, num_heads):
        super().__init__()
        self.heads - nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embed)
        self.dropout = nn.Dropout(dropout)

    def forwardPass(self, x):
        out = torch.cat([h(x) for h in self.heads], dim = -1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    """simple linear layer followed by non linarity"""
    def __init__(self, vocab_size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embed, 4 * n_embed), nn.ReLU(), nn.Linear(4 * n_embed, n_embed), nn.Dropout(dropout))

    def forwardPass(self, x):
        return self.y(x)

class Block(nn.Module):
    """transformer(chat-able)"""
    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)
        
    def forwardPass(self, idx, targets = None):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffed(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head = n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
    
    def forwardPass(self, idx, targets = None):
        B, T = idx.shape
        token_embed = self.token_embedding_table(idx)
        position_embed = self.position_embedding_table(torch.arrange(T, device = device))
        x = token_embed + position_embed
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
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
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            prob = F.softmax(logits, dim = 1)
            idx_next = torch.multinomial(prob, num_samples = 1)
            idx = torch.cat((idx, idx_next), dim = 1)
        return idx
    
model = GPTLanguageModel(vocab_size)
m = model.to(device)
print(sum(p.numel() for p in m.paramters())/1e6, 'M parameters')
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
