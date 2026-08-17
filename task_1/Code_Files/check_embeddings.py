
################################################# Code to check Differnet 5 nearest neighbour ###############################################

import numpy as np
import json
import os
BASE_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../Non_Unique")
)

 ### path\to\your\directory\ should be replaced by the path where you are downloading the folder
# BASE_PATH = '../Unique'  ###  path\to\your\directory\ should be replaced by the path where you are downloading the folder     
DIMENSIONS = [50,100,200,300]
TARGET_WORDS = ["Apple","man","Queen"]
# TARGET_WORDS = ["apple","man","queen"] ## if we used unique then lower case the words
id_to_word = {}
with open(os.path.join(BASE_PATH, 'word_to_id_nonunique.json'), 'r') as f:
    word_to_id = json.load(f)
for word, id_index in word_to_id.items():
    id_to_word[id_index] = word
# with open(os.path.join(BASE_PATH, 'word_to_id_unique.json'), 'r') as f:
#     word_to_id = json.load(f)
# for word, id_index in word_to_id.items():
#     id_to_word[id_index] = word
def get_top_5(word, vectors, word_to_id, id_to_word):
    if word not in word_to_id: return None
    idx = word_to_id[word]
    vec = vectors[idx]
    dot = np.dot(vectors, vec)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(vec)
    sims = dot / (norms + 1e-9) 
    top_indices = sims.argsort()[-6:-1][::-1]
    return [(id_to_word[i], sims[i]) for i in top_indices]
print(f"\n{'='*20} Results for non_unique{'='*20}")
# print(f"\n{'='*20} Results for unique{'='*20}")
for d in DIMENSIONS:
    print(f"\n{'='*20} Results for d = {d} {'='*20}")
    file_name = f'best_global_vectors_d{d}_nonunique.npy' if d == 200 else f'vectors_d{d}_nonunique.npy'
    # file_name = f'best_global_vectors_d{d}_unique.npy' if d == 200 else f'vectors_d{d}_unique.npy'
    vecs = np.load(os.path.join(BASE_PATH, file_name))
    for word in TARGET_WORDS:
        neighbors = get_top_5(word, vecs, word_to_id, id_to_word)
        if neighbors:
            neighbor_str = ", ".join([f"{n} ({s:.3f})" for n, s in neighbors])
            print(f"{word:<8}: {neighbor_str}")
        else:
            print(f"{word:<8}: Not in vocabulary")

