import pickle
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

############################################
# ye le tera config paths for different d
############################################

EMBEDDING_PATHS = {
    "glove": {
        50:  "embeddings/glove_d50.pkl",
        100: "embeddings/glove_d100.pkl",
        200: "embeddings/glove_d200.pkl",
        300: "embeddings/glove_d300.pkl",
    },
    "svd": {
        50:  "embeddings/svd_d50.pkl",
        100: "embeddings/svd_d100.pkl",
        200: "embeddings/svd_d200.pkl",
        300: "embeddings/svd_d300.pkl",
    }
}

NUM_TAGS = 9
HIDDEN_DIM = 128
BATCH_SIZE = 256
EPOCHS = 10
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


############################################
# Placeholder: OOV handling (to be filled later)
############################################

def handle_oov(token, embedding_dim):
    """
    Placeholder for OOV strategy.
    Future options:
      - <UNK> vector
      - subword averaging
      - prefix/suffix heuristics
    """
    return np.zeros(embedding_dim, dtype=np.float32)