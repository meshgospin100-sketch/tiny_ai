import json
import math
import os
import random
from tokenizer import SimpleBPE

WEIGHTS_FILE = "bpe_weights.json"
CONTEXT_SIZE = 4  # Looks at the last 4 subword tokens


def load_corpus(path="corpus.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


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
    return softmax(scores)


def train_model(sentences, tok, epochs=120, lr=0.15):
    V = len(tok.vocab)
    pad_id = tok.inv_vocab["<PAD>"]
    end_id = tok.inv_vocab["<END>"]

    pairs = []
    for s in sentences:
        ids = tok.encode(s) + [end_id]
        history = [pad_id] * CONTEXT_SIZE
        for tid in ids:
            pairs.append((list(history), tid))
            history = history[1:] + [tid]

    W = [[[random.uniform(-0.05, 0.05) for _ in range(V)] for _ in range(V)] for _ in range(CONTEXT_SIZE)]
    b = [0.0 for _ in range(V)]

    print(f"Training on {V} subword tokens ({len(pairs)} training steps per epoch)...")
    for epoch in range(1, epochs + 1):
        loss = 0.0
        for ctx_ids, target_id in pairs:
            probs = forward(ctx_ids, W, b, V)
            loss -= math.log(probs[target_id] + 1e-9)
            for j in range(V):
                target_p = 1.0 if j == target_id else 0.0
                grad = lr * (probs[j] - target_p)
                b[j] -= grad
                for pos, in_id in enumerate(ctx_ids):
                    W[pos][in_id][j] -= grad
        if epoch % 40 == 0:
            print(f"Epoch {epoch}/{epochs} | Loss: {loss:.2f}")

    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"W": W, "b": b}, f)
    return W, b


def reply(prompt, tok, W, b, max_tokens=25):
    V = len(tok.vocab)
    pad_id = tok.inv_vocab["<PAD>"]
    end_id = tok.inv_vocab["<END>"]

    prompt_ids = tok.encode(prompt + " ")
    history = [pad_id] * CONTEXT_SIZE
    for tid in prompt_ids:
        history = history[1:] + [tid]

    generated_ids = []
    for _ in range(max_tokens):
        probs = forward(history, W, b, V)
        next_id = random.choices(range(V), weights=probs, k=1)[0]
        if next_id == end_id:
            break
        generated_ids.append(next_id)
        history = history[1:] + [next_id]

    return tok.decode(generated_ids).strip()


if __name__ == "__main__":
    lines = load_corpus()
    tok = SimpleBPE()
    if not tok.load():
        tok.train("\n".join(lines), num_merges=40)
        tok.save()

    if os.path.exists(WEIGHTS_FILE):
        with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        W, b = data["W"], data["b"]
        print("Loaded saved BPE weights!")
    else:
        W, b = train_model(lines, tok)

    print("\nChat ready! Type anything (even brand-new words) or 'quit':")
    while True:
        user_msg = input("You: ")
        if user_msg.lower() == "quit":
            break
        print("AI:", reply(user_msg, tok, W, b))
