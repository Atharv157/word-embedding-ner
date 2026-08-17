import pickle
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_FOLDER = BASE_DIR / 'embeddings'
RESULT_FILE = BASE_DIR / 'results.txt'

def get_neighbors(bundle, word, n=5):
    t2i, i2t, matrix = bundle['t2i'], bundle['i2t'], bundle['matrix']
    if word not in t2i: 
        return None
    
    vec = matrix[t2i[word]].reshape(1, -1)
    sims = cosine_similarity(vec, matrix).flatten()
    
    indices = sims.argsort()[::-1][1:n+1]
    return [(i2t[i], sims[i]) for i in indices]

def analyze():
    test_words = ["Apple", "man", "fly", "Queen", "Washington"]
    dims = [50, 100, 200, 300]
    methods = ['unique_tf', 'non_unique_tf', 'unique_tfidf', 'non_unique_tfidf']
    
    print(f"Starting analysis. Reading from: {EMBEDDING_FOLDER}")
    
    with open(RESULT_FILE, 'w') as log:
        for method in methods:
            log.write(f"\n{'='*60}\nMETHOD: {method}\n{'='*60}\n")
            
            for d in dims:
                f_name = f"{method}_d{d}.pkl"
                f_path = EMBEDDING_FOLDER / f_name
                
                if not f_path.exists():
                    print(f"Skipping: {f_name} (File not found)")
                    continue
                
                with open(f_path, 'rb') as f:
                    bundle = pickle.load(f)
                
                log.write(f"\n--- Dimensions: {d} ---\n")
                log.write(f"{'Word'.ljust(12)} | Top 5 Neighbors\n" + "-"*50 + "\n")
                
                for word in test_words:
                    # Logic: If method is 'unique_tf' or 'unique_tfidf', search using lowercase
                    if method.startswith('unique'):
                        search_term = word.lower().strip()
                    else:
                        search_term = word
                        
                    res = get_neighbors(bundle, search_term)
                    
                    if res:
                        n_str = ", ".join([f"{n[0]}({n[1]:.2f})" for n in res])
                        log.write(f"{word.ljust(12)} | {n_str}\n")
                    else:
                        log.write(f"{word.ljust(12)} | [Missing from Vocab]\n")
    
    print(f"Analysis complete. Results saved in: {RESULT_FILE.name}")

if __name__ == '__main__':
    analyze()