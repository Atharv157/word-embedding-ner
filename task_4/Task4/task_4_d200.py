import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.metrics import f1_score
from datetime import datetime

# ================= CONFIG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# BASE_PATH = "/Nasbackup/lab_kshitij/anaskhan/cs728/"
import os

BASE_PATH = os.getcwd() + "/"
WORD2ID_PATH = BASE_PATH + "word_to_id.json"
EMBED_PATH = BASE_PATH + "/abhishek_atharv_utkarsh/best_global_vectors_d200_new.npy"
RESULT_DIR = BASE_PATH + "results/"

os.makedirs(RESULT_DIR, exist_ok=True)

EMBED_DIM = 200
HIDDEN_DIM = 128
BATCH_SIZE = 1024
EPOCHS = 10
LR = 1e-3
NUM_TAGS = 9

# ================= EMBEDDINGS =================
def load_or_create_embeddings(embed_path, word_to_id, embed_dim):
    """
    Load pretrained GloVe embeddings if available.
    Otherwise create dummy random embeddings.
    """
    if os.path.exists(embed_path):
        print(f"Loading GloVe embeddings from {embed_path}")
        return np.load(embed_path), False

    print("⚠️ GloVe embeddings not found.")
    print("Creating DUMMY random embeddings (debug mode).")

    vocab_size = len(word_to_id)
    embeddings = np.random.normal(
        loc=0.0,
        scale=0.1,
        size=(vocab_size, embed_dim)
    ).astype(np.float32)

    return embeddings, True

# ================= OOV =================
def handle_oov():
    return np.zeros(EMBED_DIM, dtype=np.float32)

# ================= DATASET =================
class NERDataset(Dataset):
    def __init__(self, tokens, labels, embeddings, word_to_id):
        self.tokens = tokens
        self.labels = labels
        self.embeddings = embeddings
        self.word_to_id = word_to_id

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        token = self.tokens[idx].lower()
        label = self.labels[idx]

        if token in self.word_to_id:
            vec = self.embeddings[self.word_to_id[token]]
        else:
            vec = handle_oov()

        return (
            torch.tensor(vec, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long)
        )

# ================= MODEL =================
class MLPTagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(EMBED_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM, NUM_TAGS)
        )

    def forward(self, x):
        return self.model(x)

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
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    f1 = f1_score(all_labels, all_preds, average="macro")
    return acc, f1

# ================= RESULT SAVING =================
def save_results(is_dummy, acc, f1):
    tag = "dummy_result" if is_dummy else "result"

    fname = (
        f"{tag}_d{EMBED_DIM}"
        f"_bs{BATCH_SIZE}"
        f"_ep{EPOCHS}"
        f"_lr{LR}.txt"
    )

    path = os.path.join(RESULT_DIR, fname)

    with open(path, "w") as f:
        f.write("Task 4: NER using Feature Learning (MLP)\n")
        f.write("=" * 50 + "\n")
        f.write(f"Embedding Type   : GloVe\n")
        f.write(f"Embedding Dim    : {EMBED_DIM}\n")
        f.write(f"Dummy Embedding  : {is_dummy}\n")
        f.write(f"Hidden Dim       : {HIDDEN_DIM}\n")
        f.write(f"Batch Size       : {BATCH_SIZE}\n")
        f.write(f"Epochs           : {EPOCHS}\n")
        f.write(f"Learning Rate    : {LR}\n")
        f.write("-" * 50 + "\n")
        f.write(f"Token Accuracy   : {acc:.4f}\n")
        f.write(f"Macro-F1 Score   : {f1:.4f}\n")
        f.write("-" * 50 + "\n")
        f.write(f"Timestamp        : {datetime.now()}\n")

    print(f"\nResults saved to: {path}")

# ================= MAIN =================
def main():
    print("Loading word_to_id...")
    with open(WORD2ID_PATH, "r") as f:
        word_to_id = json.load(f)

    embeddings, is_dummy = load_or_create_embeddings(
        EMBED_PATH,
        word_to_id,
        EMBED_DIM
    )

    print("Loading CoNLL-2003...")
    train_tokens, train_labels = load_conll_split("train")
    test_tokens, test_labels = load_conll_split("test")

    train_ds = NERDataset(train_tokens, train_labels, embeddings, word_to_id)
    test_ds = NERDataset(test_tokens, test_labels, embeddings, word_to_id)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = MLPTagger().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        loss = train_epoch(model, train_loader, optimizer, criterion)
        acc, f1 = evaluate(model, test_loader)
        print(
            f"Epoch {epoch+1:02d} | "
            f"Loss {loss:.4f} | "
            f"Token-Acc {acc:.4f} | "
            f"Macro-F1 {f1:.4f}"
        )

    print("\n===== FINAL RESULTS =====")
    print(f"Token Accuracy : {acc:.4f}")
    print(f"Macro-F1 Score : {f1:.4f}")

    save_results(is_dummy, acc, f1)

if __name__ == "__main__":
    main()
