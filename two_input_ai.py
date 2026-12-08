# Two-input neuron learning y = 1 if x1 + x2 >= 10 else 0

w1 = 0.0
w2 = 0.0
bias = 0.0
lr = 0.05

# (x1, x2, expected_y)
data = [
    (1, 2, 0),
    (2, 3, 0),
    (4, 3, 0),
    (2, 6, 0),
    (5, 5, 1),
    (6, 5, 1),
    (7, 4, 1),
    (8, 3, 1),
]

def predict(x1, x2):
    score = w1 * x1 + w2 * x2 + bias
    return 1 if score >= 0 else 0

for epoch in range(50):
    errors = 0
    for x1, x2, target in data:
        pred = predict(x1, x2)
        error = target - pred
        if error != 0:
            errors += 1
        w1 += lr * error * x1
        w2 += lr * error * x2
        bias += lr * error
    if errors == 0:
        print(f"Learned with 0 errors at epoch {epoch + 1}!")
        break

print(f"w1: {w1:.2f}, w2: {w2:.2f}, bias: {bias:.2f}")
for a, b in [(3, 4), (5, 5), (9, 2)]:
    print(f"Inputs ({a}, {b}) -> Prediction: {predict(a, b)}")
