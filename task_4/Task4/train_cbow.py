import json
import re
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ================= CONFIG =================
JSON_PATH = "updated_vocab_document_dict.json"

EMBED_DIM = 200
WINDOW = 2
EPOCHS = 5
BATCH_SIZE = 1024
LR = 1e-3

OUT_EMBED = "cbow_embeddings.npy"
OUT_W2I = "cbow_word_to_id.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = re.compile(r"\w+|[^\w\s]")

# ================= STEP 1: LOAD JSON (GloVe-style) =================
print("Loading JSON (GloVe-style access)...")
with open(JSON_PATH, "r") as f:
    raw_data = json.load(f)

print("Extracting unique passages (same as GloVe)...")
unique_passages = set()
for passages in raw_data.values():
    for _, text in passages:
        unique_passages.add(text.lower())

print(f"Unique passages: {len(unique_passages)}")

# ================= STEP 2: BUILD VOCAB =================
print("Building vocabulary...")
word_to_id = {}
corpus = []

for text in unique_passages:
    tokens = tokenizer.findall(text)
    corpus.append(tokens)
    for w in tokens:
        if w not in word_to_id:
            word_to_id[w] = len(word_to_id)

vocab_size = len(word_to_id)
print(f"Vocabulary size: {vocab_size}")

# ================= STEP 3: DATASET =================
class CBOWDataset(Dataset):
    def __init__(self, corpus, word_to_id, window):
        self.samples = []
        for tokens in corpus:
            ids = [word_to_id[w] for w in tokens if w in word_to_id]
            for i in range(window, len(ids) - window):
                context = (
                    ids[i-window:i] +
                    ids[i+1:i+window+1]
                )
                target = ids[i]
                self.samples.append((context, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ctx, tgt = self.samples[idx]
        return (
            torch.tensor(ctx, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long)
        )

print("Preparing CBOW dataset...")
dataset = CBOWDataset(corpus, word_to_id, WINDOW)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print(f"Total CBOW samples: {len(dataset)}")

# ================= STEP 4: CBOW MODEL =================
class CBOW(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.emb(x).mean(dim=1)
        return self.fc(x)

model = CBOW(vocab_size, EMBED_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

# ================= STEP 5: TRAIN =================
print("Training CBOW...")
for epoch in range(EPOCHS):
    total_loss = 0.0
    for ctx, tgt in tqdm(loader, desc=f"Epoch {epoch+1}"):
        ctx, tgt = ctx.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(ctx), tgt)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

# ================= STEP 6: SAVE =================
print("Saving embeddings and vocab...")
np.save(OUT_EMBED, model.emb.weight.detach().cpu().numpy())

with open(OUT_W2I, "w") as f:
    json.dump(word_to_id, f)

print("CBOW training finished successfully.")
