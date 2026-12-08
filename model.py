import json
import math
import os
import random

WEIGHTS_FILE = "weights.json"
CONTEXT_SIZE = 2  # Looks at up to the last 2 words before predicting the next


def load_corpus(path="corpus.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


def build_vocab(sentences):
    vocab = ["<PAD>", "<END>"]
    for s in sentences:
        for w in s.split():
            if w not in vocab:
                vocab.append(w)
    w2i = {w: i for i, w in enumerate(vocab)}
    i2w = {i: w for i, w in enumerate(vocab)}
    return vocab, w2i, i2w


def make_pairs(sentences, w2i, context_size=CONTEXT_SIZE):
    pad_id = w2i["<PAD>"]
    end_id = w2i["<END>"]
    pairs = []
    for s in sentences:
        ids = [w2i[w] for w in s.split()] + [end_id]
        history = [pad_id] * context_size
        for token_id in ids:
            pairs.append((list(history), token_id))
            history = history[1:] + [token_id]
    return pairs


def init_weights(vocab_size, context_size=CONTEXT_SIZE):
    # W[pos][in_id][out_id] sums contributions from each position in the context window
    W = [
        [[random.uniform(-0.1, 0.1) for _ in range(vocab_size)] for _ in range(vocab_size)]
        for _ in range(context_size)
    ]
    b = [0.0 for _ in range(vocab_size)]
    return W, b


def save_weights(W, b, vocab, path=WEIGHTS_FILE):
    data = {"vocab": vocab, "W": W, "b": b}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_weights(path=WEIGHTS_FILE):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def softmax(scores):
    m = max(scores)
    exps = [math.exp(x - m) for x in scores]
    total = sum(exps)
    return [e / total for e in exps]


def forward(ctx_ids, W, b, vocab_size):
    scores = list(b)
    for pos, in_id in enumerate(ctx_ids):
        row = W[pos][in_id]
        for j in range(vocab_size):
            scores[j] += row[j]
    return scores, softmax(scores)


def train(sentences, epochs=300, lr=0.15):
    vocab, w2i, i2w = build_vocab(sentences)
    V = len(vocab)
    pairs = make_pairs(sentences, w2i, CONTEXT_SIZE)
    W, b = init_weights(V, CONTEXT_SIZE)

    for epoch in range(1, epochs + 1):
        loss = 0.0
        for ctx_ids, target_id in pairs:
            _, probs = forward(ctx_ids, W, b, V)
            loss -= math.log(probs[target_id] + 1e-9)
            for j in range(V):
                target_p = 1.0 if j == target_id else 0.0
                grad = lr * (probs[j] - target_p)
                b[j] -= grad
                for pos, in_id in enumerate(ctx_ids):
                    W[pos][in_id][j] -= grad

        if epoch % 100 == 0:
            print(f"Epoch {epoch}/{epochs} | Loss: {loss:.3f}")

    save_weights(W, b, vocab)
    print(f"Saved weights to {WEIGHTS_FILE}")
    return W, b, vocab, w2i, i2w


def generate(prompt, W, b, vocab, w2i, i2w, max_words=12):
    pad_id = w2i["<PAD>"]
    words = [w for w in prompt.lower().strip().split() if w in w2i]
    if not words:
        return f"No known words in '{prompt}'. Try words like: hello, i, your, you, ai."

    history = [pad_id] * CONTEXT_SIZE
    for w in words:
        history = history[1:] + [w2i[w]]

    out = list(words)
    V = len(vocab)
    for _ in range(max_words):
        _, probs = forward(history, W, b, V)
        next_id = random.choices(range(V), weights=probs, k=1)[0]
        next_word = i2w[next_id]
        if next_word == "<END>":
            break
        out.append(next_word)
        history = history[1:] + [next_id]

    return " ".join(out)


if __name__ == "__main__":
    lines = load_corpus()
    W, b, vocab, w2i, i2w = train(lines, epochs=300, lr=0.15)
    for starter in ["hello", "your phone", "i am"]:
        print("Sample:", generate(starter, W, b, vocab, w2i, i2w))
