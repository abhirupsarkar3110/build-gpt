import torch
import torch.nn as nn
from torch.nn import functional as f

batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
device = 'cuda' if torch.cuda.isavailable() else 'cpu'
eval_iters = 200
n_embed = 32

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as f:
    text=f.read()

# Stores only the unique characters in the text
chars=sorted(list(set(text)))
vocab_size=len(chars)

# Tokenisation
# Creating a mapping of Characters from characters to integers
stoi={ ch:i for i,ch in enumerate(chars) }
itos={ i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: takes a string, outputs a list of integers
decode = lambda l: [itos[i] for i in l] # decoder: takes a list of integers, outputs a string


# Apply the encoding on the entire dataset
data=torch.tensor(encode(text), dtype=torch.long)
# print(data.shape, data.dtype)
# print(data[:1000])

# now we split the data into a training set and a validation set
n = int(0.9*len(data)) # first 90% will the training data
train_data=data[:n]
validation_data=data[n:]



def get_batch(split):
    data = train_data if split == 'train' else validation_data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:block_size+i] for i in ix])
    y = torch.stack([data[i+1:block_size+i+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x,y

xb,yb = get_batch('train')
# print('inputs: ')
# print(xb.shape)
# print(xb)
# print('targets: ')
# print(yb.shape)
# print(yb)
# print('_____')

for b in range(batch_size):
    for t in range(block_size):
        context = xb[b, :t+1]
        target = yb[b,t]
        # print(f"When context is {context.toList()}, output is {target}")


import torch
import torch.nn as nn
from torch.nn import functional as f
torch.manual_seed(1337)

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # Each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(block_size, n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets = None):
        B, T = idx.shape
        # idx and targets are both (B,T) tensors of integers
        token_emb = self.token_embedding_table(idx) #(B,T,C)
        pos_emb = self.position_embedding_table(torch.arrange(T, device = device))
        x = token_emb + pos_emb
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
            # Loss Function
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = f.cross_entropy(logits,targets)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:,-1,:] # becomes B,C
            probs = f.softmax(logits, dim = -1) # B,C
            idx_next = torch.multinomial(probs, num_samples = 1) # B,1
            idx = torch.cat((idx, idx_next), dim = 1) # B,T+1
        return idx

    
m = BigramLanguageModel(vocab_size)
m = model.to(device)

idx = torch.zeros((1,1), dtype = torch.long)


# Create a pytorch optimiser
optimiser = torch.optim.AdamW(m.parameters(), lr = learning_rate)

batch_size = 32
for steps in range(10000):
    xb, yb = get_batch('train')

    logits, loss = m(xb, yb)
    optimiser.zero_grad(set_to_none = True)
    loss.backward()
    optimiser.step()

# print(loss.item())

# print(''.join(decode(m.generate(idx, max_new_tokens = 500)[0].tolist())))

torch.manual_seed(1337)
B, T, C = 4, 32, 65
x = torch.randn((B,T,C))

xbow = torch.zeros((B,T,C))
for b in range(B):
    for t in range(T):
        xprev = x[b,:t+1]
        xbow[b,t] = torch.mean(xprev,0)

print(x[0])
print(xbow[0])





