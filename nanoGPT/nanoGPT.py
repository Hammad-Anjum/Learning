import torch
import torch.nn as nn
from torch.nn import functional as F

batch = 32
block = 8
i = 5000
eval_inter = 5000
eval_i = 5000
lr = 1e-3
embed = 32


torch.manual_seed(1)

with open('/Users/hammad/Desktop/repos/test2/work/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

#unique characters 
chars = sorted(list(set(text)))
vocab_size = len(chars)

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# Train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.85*len(data)) 
train = data[:n]
val = data[n:]

def get_batch(split):
  data = train if split == 'train' else val
  ix = torch.randint(len(data) - block, (batch,)) #sample random integer between len data and block size of size batch
  x = torch.stack([data[i:i+block] for i in ix]) # for each random batch, the data is the ith position till i+block
  y = torch.stack([data[i+ 1:i+block + 1] for i in ix]) #its y is offset by 1, meaning if x sees 45,12 y is 12 and onwards
  return x , y

class Head(nn.Module):

    #a singular self attention head
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(embed, head_size, bias=False)
        self.query = nn.Linear(embed, head_size, bias=False)
        self.value = nn.Linear(embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block, block)))

    def forward(self, x):

        B,T,C = x.shape
        k = self.key(x)   # (B, T, 16)
        q = self.query(x)   # (B, T, 16) 
        w = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5# (B, T, 16) @ (B, 16, T) ---> (B, T, T)

        w = w.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        w = F.softmax(w, dim=-1)

        out = w @ self.value(x)

        return out

#multi head attention
#using proj combines both learned reps instead of just concatinating. AI says:
# Concatenation puts the heads’ outputs side by side. proj learns how to combine those outputs.

class MHA(nn.Module):
    def __init__(self, headsize, heads):
        super().__init__()
        self.heads = nn.ModuleList([Head(headsize) for _ in range(heads)])
        self.proj = nn.Linear(heads * headsize, embed)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads] , dim=-1)
        return self.proj(out)


class FF(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed, 4* embed) , 
            nn.ReLU(),
            nn.Linear(4 * embed, embed)
            )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, embed, headsize):
        super().__init__()
        self.sa = MHA(headsize, embed//headsize)
        self.ff = FF(embed)
        self.ln1 = nn.LayerNorm(embed)
        self.ln2 = nn.LayerNorm(embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

        

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, embed)
        self.position_embedding_table = nn.Embedding(block, embed)

        self.transformer_blocks = nn.Sequential(
            Block(embed, embed//4),
            Block(embed, embed//4),
            Block(embed, embed//4)
        )
        
        self.lm_head = nn.Linear(embed, vocab_size)
        

    def forward(self, idx, targets=None):
        B , T = idx.shape
        # idx and targets are both (B,T) tensor of integers
        tokenembd = self.token_embedding_table(idx)  # (B,T,C)
        posembd = self.position_embedding_table(torch.arange(T)) # (T,C)
        x = tokenembd + posembd # (B,T,C)
        x = self.transformer_blocks(x)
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
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            #get idx of size block and not more
            idxc = idx[:,-block:]
            # get the predictions
            logits, loss = self(idxc)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = BigramLanguageModel()

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

batch_size = 32
for steps in range(i):

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    print(loss)



print(decode(model.generate(idx = torch.zeros((1, 1), dtype=torch.long), max_new_tokens=1000)[0].tolist()))