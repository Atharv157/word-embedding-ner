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

# --- 1. CONFIGURATION ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_PATH = '/users/student/pg/pg24/abhishek/gt/'
D_DIM = 200
BATCH_SIZE = 65536 
X_MAX = 100
ALPHA = 0.75
EPOCHS = 50 # 20 epochs per run for the search

LR_CANDIDATES = [0.05, 0.01]
WINDOW_CANDIDATES = [8, 10]

# --- 2. COMPONENTS ---
class GloVeDataset(Dataset):
    def _init_(self, i, j, x):
        self.i, self.j, self.x = torch.LongTensor(i), torch.LongTensor(j), torch.FloatTensor(x)
        self.log_x = torch.log(self.x)
    def _len_(self): return len(self.i)
    def _getitem_(self, idx): return self.i[idx], self.j[idx], self.x[idx], self.log_x[idx]

class GloVeModel(nn.Module):
    def _init_(self, vocab_size, embed_dim):
        super()._init_()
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

def build_global_dataloader(raw_data, word_to_id, window_size):
    print(f"\nBuilding Global Matrix for Window={window_size}...")
    # Extract unique passages
    unique_passages = set()
    for passages in raw_data.values():
        for _, text in passages:
            unique_passages.add(text.lower())
    
    # Pre-tokenize to integers for speed
    tokenized_corpus = []
    for text in unique_passages:
        tokens = [word_to_id[w] for w in text.split() if w in word_to_id]
        if tokens:
            tokenized_corpus.append(tokens)

    N = len(word_to_id)
    X = scipy.sparse.lil_matrix((N, N), dtype=np.float32)
    
    for tokens in tqdm(tokenized_corpus, desc="Processing Corpus"):
        for pos, i in enumerate(tokens):
            start = max(0, pos - window_size)
            end = min(len(tokens), pos + window_size + 1)
            for c_pos in range(start, end):
                if c_pos == pos: continue
                j = tokens[c_pos]
                X[i, j] += 1.0 / abs(pos - c_pos) # Harmonic weight
                
    X_csr = X.tocsr()
    i_idx, j_idx = X_csr.nonzero()
    return DataLoader(GloVeDataset(i_idx, j_idx, X_csr.data), batch_size=BATCH_SIZE, shuffle=True, num_workers=8)

# --- 3. EXECUTION ---
if _name_ == "_main_":
    with open(os.path.join(BASE_PATH, 'updated_vocab_document_dict.json'), 'r') as f:
        raw_data = json.load(f)
    
    vocab = sorted(raw_data.keys())
    word_to_id = {word: i for i, word in enumerate(vocab)}
    
    best_loss = float('inf')
    best_params = {}
    tuning_results = []

    for w in WINDOW_CANDIDATES:
        dataloader = build_global_dataloader(raw_data, word_to_id, w)
        
        for lr in LR_CANDIDATES:
            print(f"\n>>> Run: Window={w}, LR={lr}")
            model = GloVeModel(len(vocab), D_DIM)
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
            model.to(DEVICE)
            
            optimizer = optim.Adagrad(model.parameters(), lr=lr) # Standard GloVe optimizer
            history = []

            for epoch in range(EPOCHS):
                epoch_loss = 0
                for i, j, x, log_x in dataloader:
                    i, j, x, log_x = i.to(DEVICE), j.to(DEVICE), x.to(DEVICE), log_x.to(DEVICE)
                    optimizer.zero_grad()
                    preds = model(i, j)
                    
                    # GloVe Weighting Function
                    weights = torch.pow(x / X_MAX, ALPHA)
                    weights[weights > 1.0] = 1.0
                    
                    loss = torch.mean(weights * torch.pow(preds - log_x, 2))
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                
                avg_loss = epoch_loss / len(dataloader)
                history.append(avg_loss)
                print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.6f}")

            # Track results for plotting
            tuning_results.append({"lr": lr, "window": w, "history": history})
            
            if history[-1] < best_loss:
                best_loss = history[-1]
                best_params = {"lr": lr, "window": w, "loss": best_loss}
                
                # Save Best Vectors
                model_inner = model.module if isinstance(model, nn.DataParallel) else model
                final_vecs = (model_inner.wi.weight.data + model_inner.wj.weight.data).cpu().numpy()
                np.save(os.path.join(BASE_PATH, 'best_global_vectors_d200_new.npy'), final_vecs)

    # Save Metadata for plotting and future runs
    with open(os.path.join(BASE_PATH, 'best_global_hyperparams_new.json'), 'w') as f:
        json.dump(best_params, f)
    with open(os.path.join(BASE_PATH, 'global_tuning_history_new.json'), 'w') as f:
        json.dump(tuning_results, f)

    print(f"\nOptimization Finished! Best Config: {best_params}")