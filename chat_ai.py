import datetime

# 1. Training Data: (phrase, intent)
training_data = [
    ("hi", "greet"),
    ("hello there", "greet"),
    ("hey", "greet"),
    ("good morning", "greet"),
    ("what time is it", "time"),
    ("tell me the time", "time"),
    ("current time", "time"),
    ("clock", "time"),
    ("save a note", "note"),
    ("remember this", "note"),
    ("write a note", "note"),
    ("take a note", "note"),
]

# 2. Build Vocabulary (every unique word the AI knows)
vocab = []
for phrase, _ in training_data:
    for word in phrase.lower().split():
        if word not in vocab:
            vocab.append(word)

intents = ["greet", "time", "note"]

def text_to_numbers(text):
    words = text.lower().split()
    return [1 if w in words else 0 for w in vocab]

# 3. Initialize Weights & Biases (one neuron per intent)
weights = {intent: [0.0] * len(vocab) for intent in intents}
biases = {intent: 0.0 for intent in intents}
lr = 0.2

# 4. Training Loop
for epoch in range(50):
    errors = 0
    for phrase, target_intent in training_data:
        inputs = text_to_numbers(phrase)
        for intent in intents:
            target = 1 if intent == target_intent else 0
            score = sum(w * x for w, x in zip(weights[intent], inputs)) + biases[intent]
            pred = 1 if score > 0 else 0
            error = target - pred
            if error != 0:
                errors += 1
                for i in range(len(vocab)):
                    weights[intent][i] += lr * error * inputs[i]
                biases[intent] += lr * error
    if errors == 0:
        print(f"Trained in {epoch + 1} epochs! Vocabulary size: {len(vocab)} words.")
        break

# 5. Predict Intent & Reply
def reply(user_text):
    inputs = text_to_numbers(user_text)
    scores = {}
    for intent in intents:
        scores[intent] = sum(w * x for w, x in zip(weights[intent], inputs)) + biases[intent]
    
    best_intent = max(scores, key=scores.get)
    if scores[best_intent] <= 0:
        return "I don't recognize those words yet. Try 'hello', 'time', or 'save a note'."
    
    if best_intent == "greet":
        return "Hey! Your phone agent is online and ready."
    elif best_intent == "time":
        now = datetime.datetime.now().strftime("%H:%M:%S")
        return f"The current time is {now}."
    elif best_intent == "note":
        return "Note mode ready! (Next step: we can save what you type to a file.)"

# 6. Interactive Chat Loop
print("\nType a message (or 'quit' to exit):")
while True:
    msg = input("You: ")
    if msg.lower() == "quit":
        break
    print("AI:", reply(msg))
