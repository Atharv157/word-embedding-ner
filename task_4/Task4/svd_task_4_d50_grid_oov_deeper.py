import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.metrics import f1_score
from datetime import datetime
from itertools import product

# ================= CONFIG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# BASE_PATH = "/Nasbackup/lab_kshitij/anaskhan/cs728/"
import os

BASE_PATH = os.getcwd() + "/"
EMBED_DIR = BASE_PATH + "abhishek_atharv_utkarsh/"
RESULT_DIR = BASE_PATH + "results/"



os.makedirs(RESULT_DIR, exist_ok=True)

EMBED_DIM = 50
NUM_TAGS = 9
EPOCHS = 30

# ---- GRID ----
BATCH_SIZES = [128, 256, 512, 1024]
HIDDEN_DIMS = [128, 256]
LRS = [1e-3, 3e-4, 3e-3]

# ---- SVD CONFIG ----
SVD_VARIANTS = [
    # "unique_tf",
    # "unique_tfidf",
    "non_unique_tf",
    "non_unique_tfidf",
]

# ================= LOAD SVD EMBEDDINGS =================
def load_svd_embeddings(variant, dim):
    """
    Loads SVD embeddings from pickle file.
    """
    fname = f"{variant}_d{dim}.pkl"
    path = os.path.join(EMBED_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing SVD embedding: {path}")

    with open(path, "rb") as f:
        data = pickle.load(f)

    embeddings = data["matrix"].astype(np.float32)
    token_to_id = data["t2i"]

    print(f"Loaded SVD embeddings: {fname}")
    return embeddings, token_to_id

# ================= OOV HANDLING =================
def context_average_oov(tokens, idx, embeddings, token_to_id, window=2):
    vecs = []

    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        pos = idx + offset
        if 0 <= pos < len(tokens):
            t = tokens[pos].lower().strip()
            if t in token_to_id:
                vecs.append(embeddings[token_to_id[t]])

    if vecs:
        return np.mean(vecs, axis=0)
    return np.zeros(EMBED_DIM, dtype=np.float32)

# ================= DATASET =================
class NERDataset(Dataset):
    def __init__(self, tokens, labels, embeddings, token_to_id):
        self.tokens = tokens
        self.labels = labels
        self.embeddings = embeddings
        self.token_to_id = token_to_id

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        token = self.tokens[idx].lower().strip()
        label = self.labels[idx]

        if token in self.token_to_id:
            vec = self.embeddings[self.token_to_id[token]]
        else:
            vec = context_average_oov(
                self.tokens, idx, self.embeddings, self.token_to_id
            )

        return (
            torch.tensor(vec, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

# ================= MODEL =================
class MLPTagger(nn.Module):
    """
    200 → 256 → 128 → 9
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(EMBED_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, NUM_TAGS)
        )

    def forward(self, x):
        return self.net(x)

# ================= DATA =================
def load_conll_split(split):
    dataset = load_dataset("conll2003", split=split)
    tokens, labels = [], []

    for sent in dataset:
        tokens.extend(sent["tokens"])
        labels.extend(sent["ner_tags"])

    return tokens, labels

# ================= TRAIN / EVAL =================
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    preds, gold = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            p = torch.argmax(model(x), dim=1).cpu().numpy()
            preds.extend(p)
            gold.extend(y.numpy())

    acc = np.mean(np.array(preds) == np.array(gold))
    f1 = f1_score(gold, preds, average="macro")
    return acc, f1

# ================= RESULT SAVING =================
def save_results(acc, f1, bs, lr, hd, variant):
    fname = (
        f"svd_{variant}_d{EMBED_DIM}"
        f"_mlp256_128"
        f"_bs{bs}"
        f"_ep{EPOCHS}"
        f"_lr{lr}.txt"
    )

    path = os.path.join(RESULT_DIR, fname)

    with open(path, "w") as f:
        f.write("Task 4: NER using Feature Learning (SVD + MLP)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Embedding Type : SVD ({variant})\n")
        f.write(f"Embedding Dim  : {EMBED_DIM}\n")
        f.write(f"MLP Arch       : 200 → 256 → 128 → 9\n")
        f.write(f"Batch Size    : {bs}\n")
        f.write(f"Epochs        : {EPOCHS}\n")
        f.write(f"Learning Rate : {lr}\n")
        f.write(f"OOV Strategy  : Context avg (±2 tokens)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Token Acc     : {acc:.4f}\n")
        f.write(f"Macro-F1      : {f1:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"Timestamp     : {datetime.now()}\n")

    print(f"Saved → {fname}")

# ================= MAIN =================
def main():
    print("Loading CoNLL-2003...")
    train_tokens, train_labels = load_conll_split("train")
    test_tokens, test_labels = load_conll_split("test")

    for variant in SVD_VARIANTS:
        embeddings, token_to_id = load_svd_embeddings(variant, EMBED_DIM)

        train_ds = NERDataset(train_tokens, train_labels, embeddings, token_to_id)
        test_ds = NERDataset(test_tokens, test_labels, embeddings, token_to_id)

        for bs, hd, lr in product(BATCH_SIZES, HIDDEN_DIMS, LRS):
            print(f"\n=== SVD RUN: {variant} | bs={bs}, hd={hd}, lr={lr} ===")

            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
            test_loader = DataLoader(test_ds, batch_size=bs)

            model = MLPTagger().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()

            for epoch in range(1, EPOCHS + 1):
                loss = train_epoch(model, train_loader, optimizer, criterion)
                acc, f1 = evaluate(model, test_loader)

                print(
                    f"Epoch {epoch:02d} | "
                    f"Loss {loss:.4f} | "
                    f"Token-Acc {acc:.4f} | "
                    f"Macro-F1 {f1:.4f}"
                )

            save_results(acc, f1, bs, lr, hd, variant)

if __name__ == "__main__":
    main()
