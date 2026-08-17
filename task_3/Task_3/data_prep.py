from datasets import load_dataset
from collections import Counter
import os


def load_conll():
    
    conll = load_dataset("conll2003")
    ner_feature = conll["train"].features["ner_tags"]
    ner_names = ner_feature.feature.names
    return conll, ner_names


def to_sentences_and_tags(split_ds, label_names):
    """
      - sentences: List[List[str]]
      - tags:      List[List[str]]
    """
    sentences = []
    tags = []

    for item in split_ds:
        toks = item["tokens"]
        tag_ids = item["ner_tags"]
        tag_str = [label_names[i] for i in tag_ids]

        sentences.append(toks)
        tags.append(tag_str)

    return sentences, tags


def prepare_data(save_stats=True, results_dir="results"):
   
    conll, ner_names = load_conll()

    sents_train, tags_train = to_sentences_and_tags(conll["train"], ner_names)
    sents_val, tags_val = to_sentences_and_tags(conll["validation"], ner_names)
    sents_test, tags_test = to_sentences_and_tags(conll["test"], ner_names)

    if save_stats:
        os.makedirs(results_dir, exist_ok=True)

        with open(os.path.join(results_dir, "dataset_info.txt"), "w") as f:
            f.write("CoNLL-2003 Dataset Info\n")
            f.write("========================\n\n")
            f.write(f"Train sentences: {len(sents_train)}\n")
            f.write(f"Validation sentences: {len(sents_val)}\n")
            f.write(f"Test sentences: {len(sents_test)}\n\n")
            f.write("NER Tag Set:\n")
            f.write(", ".join(ner_names) + "\n\n")

            flat_train_tags = Counter(t for seq in tags_train for t in seq)
            f.write("Top 10 most frequent tags in train:\n")
            for tag, cnt in flat_train_tags.most_common(10):
                f.write(f"{tag:7s} {cnt}\n")

    return (
        sents_train, tags_train,
        sents_val, tags_val,
        sents_test, tags_test,
        ner_names
    )
