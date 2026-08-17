import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import scipy.sparse
import numpy as np
import json
import time
import os
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 131072
X_MAX = 100
ALPHA = 0.75
EPOCHS = 50 
BASE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

NON_UNIQUE_PATH = os.path.join(BASE_PATH, "task1", "Non_Unique")
os.makedirs(NON_UNIQUE_PATH, exist_ok=True)
 
D_TARGETS = [50, 100, 300]

class GloVeDataset(Dataset):
    def __init__(self, i, j, x):
        self.i, self.j, self.x = torch.LongTensor(i), torch.LongTensor(j), torch.FloatTensor(x)
        self.log_x = torch.log(self.x)
    def __len__(self): return len(self.i)
    def __getitem__(self, idx): return self.i[idx], self.j[idx], self.x[idx], self.log_x[idx]

class GloVeModel(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.wi = nn.Embedding(vocab_size, embed_dim)
        self.wj = nn.Embedding(vocab_size, embed_dim)
        self.bi = nn.Embedding(vocab_size, 1)
        self.bj = nn.Embedding(vocab_size, 1)
        nn.init.uniform_(self.wi.weight, -0.1, 0.1)
        nn.init.uniform_(self.wj.weight, -0.1, 0.1)
        nn.init.zeros_(self.bi.weight)
        nn.init.zeros_(self.bj.weight)

    def forward(self, i, j):
        w_i, w_j = self.wi(i), self.wj(j)
        b_i, b_j = self.bi(i).squeeze(), self.bj(j).squeeze()
        return torch.sum(w_i * w_j, dim=1) + b_i + b_j


if __name__ == "__main__":
    with open(os.path.join(NON_UNIQUE_PATH, 'best_global_hyperparams_nonunique.json'), 'r') as f:
        best_cfg = json.load(f)
    BEST_LR = best_cfg['lr']
    BEST_WINDOW = best_cfg['window']
    with open(os.path.join(BASE_PATH, 'updated_vocab_document_dict.json'), 'r') as f:
        raw_data = json.load(f)
    unique_vocab = set(raw_data.keys())   
    vocab = sorted(list(unique_vocab))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    vocab_size = len(vocab)
    print(f"Building  Matrix (Window={BEST_WINDOW})...")
    unique_passages = set()
    for passages in raw_data.values():
        for _, text in passages:
            unique_passages.add(text)
    X = scipy.sparse.lil_matrix((vocab_size, vocab_size), dtype=np.float32)
    for text in tqdm(unique_passages, desc="Processing Unique Corpus"):
        tokens = [word_to_id[w] for w in text.split() if w in word_to_id]
        for pos, i in enumerate(tokens):
            start = max(0, pos - BEST_WINDOW)
            end = min(len(tokens), pos + BEST_WINDOW + 1)

            for c_pos in range(start, end):
                if c_pos == pos:
                    continue
                j = tokens[c_pos]
                X[i, j] += 1.0 / abs(pos - c_pos)

    X_csr = X.tocsr()
    i_idx, j_idx = X_csr.nonzero()

    dataloader = DataLoader(
        GloVeDataset(i_idx, j_idx, X_csr.data),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=8
    )

    final_loss_histories = {}

    for d in D_TARGETS:
        print(f"\n Training Dimension d={d}")
        model = GloVeModel(vocab_size, d).to(DEVICE)
        optimizer = optim.Adagrad(model.parameters(), lr=BEST_LR)

        dimension_losses = []

        for epoch in range(EPOCHS):
            epoch_loss = 0.0

            for i, j, x, log_x in dataloader:
                i = i.to(DEVICE)
                j = j.to(DEVICE)
                x = x.to(DEVICE)
                log_x = log_x.to(DEVICE)

                optimizer.zero_grad()
                preds = model(i, j)

                weights = torch.pow(x / X_MAX, ALPHA)
                weights[weights > 1.0] = 1.0

                loss = torch.mean(weights * (preds - log_x) ** 2)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            dimension_losses.append(avg_loss)
            print(f"d={d} | Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f}")

        final_loss_histories[f"d_{d}"] = dimension_losses

        final_vecs = (model.wi.weight.data + model.wj.weight.data).cpu().numpy()
        vector_path = os.path.join(NON_UNIQUE_PATH, f'vectors_d{d}_nonunique.npy')
        np.save(vector_path, final_vecs)

    loss_path = os.path.join(NON_UNIQUE_PATH, 'final_dimensions_loss_nonunique.json')
    
    with open(loss_path, 'w') as f:
        json.dump(final_loss_histories, f)

    print("Training done")
