import math
import random

# 1. Training Corpus (The sentences your AI learns to speak from)
corpus = [
    "hello i am your phone agent",
    "i am ready to help you",
    "your phone is running python in termux",
    "i learn every word from scratch",
    "hello how can i help you today",
    "you are building an ai model on your phone",
]

# 2. Build Vocabulary + Special <END> Token
vocab = ["<END>"]
for sentence in corpus:
    for word in sentence.split():
        if word not in vocab:
            vocab.append(word)

word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for i, w in enumerate(vocab)}
V = len(vocab)

# 3. Create Training Pairs: (current_word_index, next_word_index)
pairs = []
for sentence in corpus:
    words = sentence.split() + ["<END>"]
    for i in range(len(words) - 1):
        pairs.append((word_to_idx[words[i]], word_to_idx[words[i + 1]]))

# 4. Initialize Weight Matrix (V inputs x V outputs) & Biases
# weights[in_idx][out_idx] = strength of connection from word A to word B
weights = [[random.uniform(-0.1, 0.1) for _ in range(V)] for _ in range(V)]
biases = [0.0 for _ in range(V)]
lr = 0.2

def softmax(scores):
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]

# 5. Train the Neural Network (Cross-Entropy + Gradient Descent)
print(f"Training on {V} unique words...")
for epoch in range(400):
    total_loss = 0.0
    for in_idx, target_idx in pairs:
        # Forward pass: get scores for every possible next word
        scores = [weights[in_idx][j] + biases[j] for j in range(V)]
        probs = softmax(scores)
        
        total_loss -= math.log(probs[target_idx] + 1e-9)
        
        # Backward pass: push target word probability UP, others DOWN
        for j in range(V):
            target_prob = 1.0 if j == target_idx else 0.0
            error = probs[j] - target_prob
            weights[in_idx][j] -= lr * error
            biases[j] -= lr * error

    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1} | Loss: {total_loss:.3f}")

# 6. Generate a Reply Word-by-Word
def generate(start_word, max_words=12):
    w = start_word.lower().strip()
    if w not in word_to_idx:
        return f"(I haven't learned the word '{w}' yet! Try: hello, i, your, you)"
    
    result = [w]
    curr_idx = word_to_idx[w]
    
    for _ in range(max_words):
        scores = [weights[curr_idx][j] + biases[j] for j in range(V)]
        probs = softmax(scores)
        
        # Pick the next word weighted by its learned probability
        next_idx = random.choices(range(V), weights=probs, k=1)[0]
        next_word = idx_to_word[next_idx]
        
        if next_word == "<END>":
            break
        result.append(next_word)
        curr_idx = next_idx
        
    return " ".join(result)

# 7. Interactive Loop
print("\nType a starting word (e.g., 'hello', 'i', 'your') or 'quit':")
while True:
    user_in = input("Start word: ")
    if user_in.lower() == "quit":
        break
    print("AI:", generate(user_in))
