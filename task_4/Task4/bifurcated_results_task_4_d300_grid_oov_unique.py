import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.metrics import classification_report
from datetime import datetime
from itertools import product

# ================= CONFIG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE_PATH = "/Nasbackup/lab_kshitij/anaskhan/cs728/"
WORD2ID_PATH = BASE_PATH + "word_to_id_unique.json"
EMBED_PATH = BASE_PATH + "abhishek_atharv_utkarsh/vectors_d300_unique.npy"
RESULT_DIR = BASE_PATH + "results/"




os.makedirs(RESULT_DIR, exist_ok=True)

EMBED_DIM = 300
NUM_TAGS = 9
EPOCHS = 30

# ---- GRID ----
BATCH_SIZES = [128, 256, 512, 1024]
HIDDEN_DIMS = [128, 256]
LRS = [1e-3, 3e-4, 3e-3]

# ================= EMBEDDINGS =================
def load_or_create_embeddings(embed_path, word_to_id, embed_dim):
    if os.path.exists(embed_path):
        print(f"Loading embeddings from {embed_path}")
        return np.load(embed_path), False

    print("⚠️ Embeddings not found → using DUMMY embeddings")
    vocab_size = len(word_to_id)
    embeddings = np.random.normal(
        0.0, 0.1, (vocab_size, embed_dim)
    ).astype(np.float32)

    return embeddings, True

# ================= OOV HANDLING =================
def context_average_oov(tokens, idx, embeddings, word_to_id, window=2):
    vecs = []
    for offset in range(-window, window + 1):
        if offset == 0:
            continue
        pos = idx + offset
        if 0 <= pos < len(tokens):
            w = tokens[pos].lower()
            if w in word_to_id:
                vecs.append(embeddings[word_to_id[w]])
    if vecs:
        return np.mean(vecs, axis=0)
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
            vec = context_average_oov(
                self.tokens, idx, self.embeddings, self.word_to_id
            )

        return (
            torch.tensor(vec, dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

# ================= MODEL =================
class MLPTagger(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(EMBED_DIM, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, NUM_TAGS)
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

def evaluate(model, loader, label_names):
    model.eval()
    preds, gold = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            p = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(p)
            gold.extend(y.numpy())

    acc = np.mean(np.array(preds) == np.array(gold))

    report_dict = classification_report(
        gold,
        preds,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )

    macro_f1 = report_dict["macro avg"]["f1-score"]

    return acc, macro_f1, report_dict

# ================= SAVE RESULTS =================
def save_results(is_dummy, epoch_reports, bs, lr, hd):
    tag = "dummy_result" if is_dummy else "bifurcated_result_unique"

    fname = (
        f"{tag}_d{EMBED_DIM}"
        f"_hd{hd}"
        f"_bs{bs}"
        f"_ep{EPOCHS}"
        f"_lr{lr}.txt"
    )

    path = os.path.join(RESULT_DIR, fname)

    with open(path, "w") as f:
        f.write("Task 4: NER using Feature Learning (MLP)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Embedding Dim  : {EMBED_DIM}\n")
        f.write(f"Hidden Dim     : {hd}\n")
        f.write(f"Batch Size     : {bs}\n")
        f.write(f"Epochs         : {EPOCHS}\n")
        f.write(f"Learning Rate  : {lr}\n")
        f.write(f"OOV Strategy   : Context avg (±2 tokens)\n")
        f.write(f"Dummy Embed    : {is_dummy}\n")
        f.write("=" * 60 + "\n\n")
        f.write("FULL CLASSIFICATION REPORT (PER EPOCH)\n\n")

        json.dump(epoch_reports, f, indent=4)

    print(f"Saved → {fname}")

# ================= MAIN =================
def main():
    with open(WORD2ID_PATH) as f:
        word_to_id = json.load(f)

    embeddings, is_dummy = load_or_create_embeddings(
        EMBED_PATH, word_to_id, EMBED_DIM
    )

    print("Loading CoNLL-2003...")
    dataset = load_dataset("conll2003")

    label_names = dataset["train"].features["ner_tags"].feature.names

    train_tokens, train_labels = load_conll_split("train")
    test_tokens, test_labels = load_conll_split("test")

    train_ds = NERDataset(train_tokens, train_labels, embeddings, word_to_id)
    test_ds = NERDataset(test_tokens, test_labels, embeddings, word_to_id)

    for bs, hd, lr in product(BATCH_SIZES, HIDDEN_DIMS, LRS):
        print(f"\n=== RUN: bs={bs}, hd={hd}, lr={lr} ===")

        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=bs)

        model = MLPTagger(hd).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        all_epoch_reports = []

        for epoch in range(1, EPOCHS + 1):
            loss = train_epoch(model, train_loader, optimizer, criterion)
            acc, f1, report = evaluate(model, test_loader, label_names)

            print(
                f"Epoch {epoch:02d} | "
                f"Loss {loss:.4f} | "
                f"Token-Acc {acc:.4f} | "
                f"Macro-F1 {f1:.4f}"
            )

            all_epoch_reports.append({
                "epoch": epoch,
                "loss": float(loss),
                "accuracy": float(acc),
                "macro_f1": float(f1),
                "classwise": report
            })

        save_results(is_dummy, all_epoch_reports, bs, lr, hd)

if __name__ == "__main__":
    main()
