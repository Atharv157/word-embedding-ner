import os
import sklearn_crfsuite
from seqeval.metrics import classification_report, f1_score
from sklearn.metrics import accuracy_score

from utils import set_seed
from data_prep import prepare_data
from features import sent_features, save_feature_inventory


# Configuration


WINDOW = 2          # best: 2, allowed: 1,2,3,4, beyonf that the results drop.
USE_BIGRAMS = True  # strong baseline found using TRUE

C1 = 0.1
C2 = 0.1
MAX_ITER = 200

RESULTS_DIR = "results"


def flatten(seqs):
    return [x for seq in seqs for x in seq]


def save_feature_analysis(crf_model, results_dir="results", top_k=40):
    
    output_path = os.path.join(results_dir, "task3_feature_analysis.txt")

    with open(output_path, "w") as f:

        # State features (global) 
        items = list(crf_model.state_features_.items())
        items.sort(key=lambda x: abs(x[1]), reverse=True)

        f.write("Top STATE features (by absolute weight)\n")
        f.write("=========================================\n\n")

        for (attr, label), w in items[:top_k]:
            f.write(f"{w:+.4f}  {label:7s}  {attr}\n")

        # Transition features 
        f.write("\n\nTop TRANSITION features (by absolute weight)\n")
        f.write("=============================================\n\n")

        items = list(crf_model.transition_features_.items())
        items.sort(key=lambda x: abs(x[1]), reverse=True)

        for (prev, curr), w in items[:top_k]:
            f.write(f"{w:+.4f}  {prev:7s} -> {curr:7s}\n")

        # Label-specific analysis
        labels = sorted({lab for (_, lab) in crf_model.state_features_.keys()})

        for lab in labels:
            f.write(f"\n\nTop STATE features for label {lab}\n")
            f.write("====================================\n\n")

            items = [
                ((attr, l), w)
                for (attr, l), w in crf_model.state_features_.items()
                if l == lab
            ]
            items.sort(key=lambda x: x[1], reverse=True)

            for (attr, l), w in items[:top_k]:
                f.write(f"{w:+.4f}  {l:7s}  {attr}\n")


def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed()

   
    (
        sents_train, tags_train,
        sents_val, tags_val,
        sents_test, tags_test,
        ner_names
    ) = prepare_data(save_stats=True, results_dir=RESULTS_DIR)

    
    save_feature_inventory(
        sents_train,
        window=WINDOW,
        use_bigrams=USE_BIGRAMS,
        results_dir=RESULTS_DIR
    )

    
    X_train = [sent_features(s, window=WINDOW, use_bigrams=USE_BIGRAMS) for s in sents_train]
    X_val   = [sent_features(s, window=WINDOW, use_bigrams=USE_BIGRAMS) for s in sents_val]
    X_test  = [sent_features(s, window=WINDOW, use_bigrams=USE_BIGRAMS) for s in sents_test]

    
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=C1,
        c2=C2,
        max_iterations=MAX_ITER,
        all_possible_transitions=True
    )

    crf.fit(X_train, tags_train)

    
    val_pred = crf.predict(X_val)
    test_pred = crf.predict(X_test)

    
    val_f1 = f1_score(tags_val, val_pred)
    test_f1 = f1_score(tags_test, test_pred)

    val_tok_acc = accuracy_score(flatten(tags_val), flatten(val_pred))
    test_tok_acc = accuracy_score(flatten(tags_test), flatten(test_pred))

    report = classification_report(tags_test, test_pred)

    
    with open(os.path.join(RESULTS_DIR, "task3_metrics_2.txt"), "w") as f:
        f.write("Task 3 - CRF NER Results\n")
        f.write("========================\n\n")
        f.write(f"WINDOW: {WINDOW}\n")
        f.write(f"USE_BIGRAMS: {USE_BIGRAMS}\n")
        f.write(f"C1: {C1}\n")
        f.write(f"C2: {C2}\n")
        f.write(f"MAX_ITER: {MAX_ITER}\n\n")

        f.write("Entity-level F1\n")
        f.write(f"Validation F1: {val_f1:.4f}\n")
        f.write(f"Test F1: {test_f1:.4f}\n\n")

        f.write("Token Accuracy\n")
        f.write(f"Validation token acc: {val_tok_acc:.4f}\n")
        f.write(f"Test token acc: {test_tok_acc:.4f}\n\n")

        f.write("Detailed Classification Report (TEST)\n")
        f.write(report)

    # Save feature weight analysis
    save_feature_analysis(crf, results_dir=RESULTS_DIR, top_k=40)

    print("Task 3 completed. Results saved in 'results/' directory.")


if __name__ == "__main__":
    main()
