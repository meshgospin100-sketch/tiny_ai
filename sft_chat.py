import json
import math
import os
import random
from tokenizer import SimpleBPE

SFT_WEIGHTS_FILE = "sft_weights.json"
CONTEXT_SIZE = 4

# Small conversational pairs for Supervised Fine-Tuning (SFT)
sft_pairs_text = [
    ("hello", "hi there i am your phone ai"),
    ("who are you", "i am a tiny ai running in termux"),
    ("what can you do", "i predict tokens and learn from text"),
    ("are you real", "i am a small neural model on your phone"),
    ("help me", "tell me what you are building today"),
]


def load_corpus(path="corpus.txt"):
    if not os.path.exists(path):
        return []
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


def init_weights(V):
    return (
        [[[random.uniform(-0.05, 0.05) for _ in range(V)] for _ in range(V)] for _ in range(CONTEXT_SIZE)],
        [0.0 for _ in range(V)],
    )


def train_sft(pairs, tok, W=None, b=None, epochs=140, lr=0.12):
    V = len(tok.vocab)
    pad_id = tok.inv_vocab["<PAD>"]
    end_id = tok.inv_vocab["<END>"]
    if W is None or b is None:
        W, b = init_weights(V)

    examples = []
    for q, a in pairs:
        full_text = f"user: {q.lower().strip()} | ai: {a.lower().strip()}"
        ids = tok.encode(full_text) + [end_id]
        history = [pad_id] * CONTEXT_SIZE
        for tid in ids:
            examples.append((list(history), tid))
            history = history[1:] + [tid]

    print(f"Running SFT across {len(pairs)} chat pairs ({len(examples)} token steps/epoch)...")
    for epoch in range(1, epochs + 1):
        loss = 0.0
        for ctx_ids, target_id in examples:
            probs = forward(ctx_ids, W, b, V)
            loss -= math.log(probs[target_id] + 1e-9)
            for j in range(V):
                target_p = 1.0 if j == target_id else 0.0
                grad = lr * (probs[j] - target_p)
                b[j] -= grad
                for pos, in_id in enumerate(ctx_ids):
                    W[pos][in_id][j] -= grad
        if epoch % 35 == 0:
            print(f"SFT Epoch {epoch}/{epochs} | Loss: {loss:.2f}")

    with open(SFT_WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"W": W, "b": b}, f)
    return W, b


def generate_reply(user_msg, tok, W, b, max_tokens=30):
    V = len(tok.vocab)
    pad_id = tok.inv_vocab["<PAD>"]
    end_id = tok.inv_vocab["<END>"]

    prompt = f"user: {user_msg.lower().strip()} | ai: "
    history = [pad_id] * CONTEXT_SIZE
    for tid in tok.encode(prompt):
        history = history[1:] + [tid]

    out_ids = []
    for _ in range(max_tokens):
        probs = forward(history, W, b, V)
        next_id = random.choices(range(V), weights=probs, k=1)[0]
        if next_id == end_id:
            break
        out_ids.append(next_id)
        history = history[1:] + [next_id]

    return tok.decode(out_ids).strip()


if __name__ == "__main__":
    corpus_lines = load_corpus()
    tok = SimpleBPE()
    if not tok.load():
        all_text = "\n".join(corpus_lines + [f"user: {q} | ai: {a}" for q, a in sft_pairs_text])
        tok.train(all_text, num_merges=40)
        tok.save()

    if os.path.exists(SFT_WEIGHTS_FILE):
        with open(SFT_WEIGHTS_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        W, b = saved["W"], saved["b"]
        print("Loaded saved SFT weights!")
    else:
        W, b = train_sft(sft_pairs_text, tok)

    print("\nSFT Chat ready! Type a message or 'quit':")
    while True:
        msg = input("You: ")
        if msg.lower() == "quit":
            break
        print("AI:", generate_reply(msg, tok, W, b))
