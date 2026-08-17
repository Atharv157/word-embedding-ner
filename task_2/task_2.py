import json
import numpy as np
import pickle
import re
import os
from scipy.sparse import csr_matrix, diags
from sklearn.decomposition import TruncatedSVD
from tqdm import tqdm
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

file_input_path = PROJECT_ROOT / 'updated_vocab_document_dict.json'
embedding_folder = BASE_DIR / 'embeddings'

def build_mappings_and_docs(data):
    t_maps = {'nu': {'t2i': {}, 'i2t': {}}, 'u': {'t2i': {}, 'i2t': {}}}
    docid2idx = {}
    idx2content = {}
    u_count, d_count = 0, 0
    
    print("Pre-processing vocabulary and documents...")
    for term in data.keys():
        # Non-Unique
        if term not in t_maps['nu']['t2i']:
            idx = len(t_maps['nu']['t2i'])
            t_maps['nu']['t2i'][term] = idx
            t_maps['nu']['i2t'][idx] =  term
        # Unique
        norm = term.lower().strip()
        if norm not in t_maps['u']['t2i']:
            t_maps['u']['t2i'][norm] = u_count
            t_maps['u']['i2t'][u_count] = norm
            u_count += 1
        # Docs
        for d_id, content in data[term]:
            if d_id not in docid2idx:
                docid2idx[d_id] = d_count
                idx2content[d_count] = content
                d_count += 1
    return t_maps, idx2content, d_count

def generate_embeddings():
    if not file_input_path.exists():
        print(f"Error: Could not find input file at {file_input_path}")
        return

    with open(file_input_path, 'r') as f:
        data = json.load(f)
    
    t_maps, idx2content, num_docs = build_mappings_and_docs(data)
    containers = {'nu': {'r': [], 'c': [], 'v': []}, 'u': {'r': [], 'c': [], 'v': []}}
    tokenizer = re.compile(r"\w+|[^\w\s]")

    print("Parsing the documents")
    for d_idx, content in tqdm(idx2content.items()):
        tokens = tokenizer.findall(content)
        counts = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        
        for t, count in counts.items():
            if t in t_maps['nu']['t2i']:
                containers['nu']['r'].append(t_maps['nu']['t2i'][t])
                containers['nu']['c'].append(d_idx)
                containers['nu']['v'].append(count)
            lt = t.lower().strip()
            if lt in t_maps['u']['t2i']:
                containers['u']['r'].append(t_maps['u']['t2i'][lt])
                containers['u']['c'].append(d_idx)
                containers['u']['v'].append(count)

    embedding_folder.mkdir(parents=True, exist_ok=True)
    
    dims = [50, 100, 200, 300]

    for mode in ['u', 'nu']:
        shape = (len(t_maps[mode]['t2i']), num_docs)
        Z_raw = csr_matrix((containers[mode]['v'], (containers[mode]['r'], containers[mode]['c'])), shape=shape)
        
        Z_tfidf = Z_raw.copy().astype(float)
        Z_tfidf.data = np.log1p(Z_tfidf.data)
        idf = np.log(num_docs / (1 + np.array((Z_raw > 0).sum(axis=1)).flatten()))
        Z_tfidf = diags(idf) @ Z_tfidf

        for matrix, flavor in [(Z_raw, 'tf'), (Z_tfidf, 'tfidf')]:
            for d in dims:
                print(f"Decomposing {mode}_{flavor} d={d}...")
                svd = TruncatedSVD(n_components=d, random_state=42)
                u_sigma = svd.fit_transform(matrix)
                
                mode_str = 'unique' if mode=='u' else 'non_unique'
                out_file = embedding_folder / f"{mode_str}_{flavor}_d{d}.pkl"
                
                with open(out_file, 'wb') as f:
                    pickle.dump({'matrix': u_sigma, 't2i': t_maps[mode]['t2i'], 'i2t': t_maps[mode]['i2t']}, f)
                print(f"Saved: {out_file.name}")

if __name__ == '__main__':
    generate_embeddings()