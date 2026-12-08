# A tiny single-neuron model learning y = 1 if x >= 5 else 0

weights = 0.0
bias = 0.0
learning_rate = 0.1

# Simple training examples: (input_x, expected_y)
data = [
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (6, 1),
    (7, 1),
    (8, 1),
    (9, 1),
]

def predict(x):
    score = weights * x + bias
    return 1 if score >= 0 else 0

for epoch in range(30):
    errors = 0
    for x, target in data:
        pred = predict(x)
        error = target - pred
        if error != 0:
            errors += 1
        weights += learning_rate * error * x
        bias += learning_rate * error
    if errors == 0:
        print(f"Learned with 0 errors at epoch {epoch + 1}!")
        break

print(f"Final weight: {weights:.2f}, bias: {bias:.2f}")
for test_x in [2, 5, 8]:
    print(f"Input {test_x} -> Prediction: {predict(test_x)}")
