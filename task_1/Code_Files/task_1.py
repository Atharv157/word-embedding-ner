import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import scipy.sparse
import numpy as np
import json
import os
import time
from tqdm import tqdm
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
save_path = os.path.join(
    BASE_PATH,
    "task1",
    "Non_Unique",
    "word_to_id_nonunique.json"
)

D_DIM = 200
BATCH_SIZE = 131072
X_MAX = 100
ALPHA = 0.75
EPOCHS = 50
LR_CANDIDATES = [0.05, 0.01]
WINDOW_CANDIDATES = [8, 10]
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
def build_global_dataloader(unique_passages, word_to_id, window_size):
    print(f"\nBuilding Global Matrix for Window={window_size}...")
    N = len(word_to_id)
    X = scipy.sparse.lil_matrix((N, N), dtype=np.float32)
    for text in tqdm(unique_passages, desc="Processing Corpus"):
        tokens = [word_to_id[w] for w in text.split() if w in word_to_id]
        for pos, i in enumerate(tokens):
            start = max(0, pos - window_size)
            end = min(len(tokens), pos + window_size + 1)
            for c_pos in range(start, end):
                if c_pos == pos: continue
                j = tokens[c_pos]
                X[i, j] += 1.0 / abs(pos - c_pos)
    X_csr = X.tocsr()
    i_idx, j_idx = X_csr.nonzero()
    return DataLoader(GloVeDataset(i_idx, j_idx, X_csr.data), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
if __name__ == "__main__":
    print(f"Loading data from {BASE_PATH}...")
    with open(os.path.join(BASE_PATH, 'updated_vocab_document_dict.json'), 'r') as f: ###### this dataset should be there in the base path
        raw_data = json.load(f)
    unique_vocab = set(raw_data.keys())
    vocab = sorted(list(unique_vocab))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(word_to_id, f)

    unique_passages = set()
    for passages in raw_data.values():
        for _, text in passages:
            unique_passages.add(text)

    best_loss = float('inf')
    best_params = {}

    for w in WINDOW_CANDIDATES:
        dataloader = build_global_dataloader(unique_passages, word_to_id, w)
        
        for lr in LR_CANDIDATES:
            print(f"\n>>> Starting Run: Window={w}, LR={lr} on {DEVICE}")
            model = GloVeModel(len(vocab), D_DIM).to(DEVICE)
            optimizer = optim.Adagrad(model.parameters(), lr=lr)
            
            for epoch in range(EPOCHS):
                epoch_loss = 0
                for i, j, x, log_x in dataloader:
                    i, j, x, log_x = i.to(DEVICE), j.to(DEVICE), x.to(DEVICE), log_x.to(DEVICE)
                    optimizer.zero_grad()
                    preds = model(i, j)
                    weights = torch.pow(x / X_MAX, ALPHA); weights[weights > 1.0] = 1.0
                    loss = torch.mean(weights * torch.pow(preds - log_x, 2))
                    loss.backward(); optimizer.step()
                    epoch_loss += loss.item()
                
                avg_loss = epoch_loss / len(dataloader)
                print(f"W={w} | LR={lr} | Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_params = {"lr": lr, "window": w, "loss": best_loss}
                final_vecs = (model.wi.weight.data + model.wj.weight.data).cpu().numpy()
                save_dir = os.path.join(BASE_PATH, "task1", "Non_Unique")
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, "best_global_vectors_d200_nonunique.npy")
                np.save(save_path, final_vecs)

    save_dir = os.path.join(BASE_PATH, "task1", "Non_Unique")
    os.makedirs(save_dir, exist_ok=True)
    hyperparam_path = os.path.join(
    save_dir,
    "best_global_hyperparams_nonunique.json")
    with open(hyperparam_path, "w") as f:
        json.dump(best_params, f)
    print(f"\n Best Config: {best_params}")

