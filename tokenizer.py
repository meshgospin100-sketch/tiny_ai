import json
import os
from collections import Counter

TOK_FILE = "tokenizer.json"


class SimpleBPE:
    def __init__(self):
        self.vocab = {}       # id -> token_str
        self.inv_vocab = {}   # token_str -> id
        self.merges = []      # list of (pair_tuple, new_id)

    def train(self, text, num_merges=40):
        # Start with special tokens + all printable ASCII chars so ANY English word works
        specials = ["<PAD>", "<END>", " "]
        base_chars = [chr(i) for i in range(33, 127)]
        all_base = specials + [c for c in base_chars if c not in specials]

        self.vocab = {i: tok for i, tok in enumerate(all_base)}
        self.inv_vocab = {tok: i for i, tok in self.vocab.items()}
        self.merges = []

        # Convert training text into list of base IDs
        ids = [self.inv_vocab[ch] for ch in text if ch in self.inv_vocab]

        for _ in range(num_merges):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            best_pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break

            new_id = len(self.vocab)
            merged_str = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.vocab[new_id] = merged_str
            self.inv_vocab[merged_str] = new_id
            self.merges.append((best_pair, new_id))

            # Replace best_pair across ids
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

    def encode(self, text):
        ids = [self.inv_vocab[ch] for ch in text.lower() if ch in self.inv_vocab]
        for pair, new_id in self.merges:
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i in self.vocab and self.vocab[i] not in ("<PAD>", "<END>"))

    def save(self, path=TOK_FILE):
        data = {
            "vocab": {str(k): v for k, v in self.vocab.items()},
            "merges": [[list(pair), new_id] for pair, new_id in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self, path=TOK_FILE):
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = {int(k): v for k, v in data["vocab"].items()}
        self.inv_vocab = {v: int(k) for k, v in data["vocab"].items()}
        self.merges = [(tuple(pair), new_id) for pair, new_id in data["merges"]]
        return True
