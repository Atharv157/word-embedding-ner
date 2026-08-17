import ijson
from collections import deque

FILE_PATH = "/Nasbackup/lab_kshitij/anaskhan/cs728/updated_vocab_document_dict.json"

START_N = 5
END_N = 5


def print_word_block(word, passages):
    print(f"\nWord: {word}")
    print("-" * (6 + len(word)))
    if passages:
        doc_id, text = passages[0]
        print(f"  Doc ID : {doc_id}")
        print(f"  Text   : {text[:150]}...")
    else:
        print("  (no passages)")


def preview_start_and_end(path):
    last_items = deque(maxlen=END_N)

    with open(path, "r") as f:
        for idx, (word, passages) in enumerate(ijson.kvitems(f, "")):

            # print first few
            if idx < START_N:
                print_word_block(word, passages)

            # keep track of last few
            last_items.append((word, passages))

    print("\n" + "=" * 40)
    print("Last few entries")
    print("=" * 40)

    for word, passages in last_items:
        print_word_block(word, passages)


if __name__ == "__main__":
    preview_start_and_end(FILE_PATH)
