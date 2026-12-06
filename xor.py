from nn import * 

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

Y = np.array([
    [0],
    [1],
    [1],
    [0],
])


batch_size = 20
batches_count = 100000

NN = [
    Dense(2, 2),
    Sigmoid(),
    Dense(2, 1),
    Sigmoid(),
]

def forward(NeuralNetwork, X):
    pred = X
    for layer in NeuralNetwork:
        pred = layer.forward(pred)

    return pred

loss = MSE()

print("--------BEFORE----------")
for i, sample in enumerate(X):
    pred = forward(NN, sample)
    print(f"X={sample} | Y={pred} | expected={Y[i]}")

for i, layer in enumerate(NN):
    if isinstance(layer, Dense):
        print(f"Layer {i}")
        print("Weight gradient:", layer.dw)
        print("Bias gradient:", layer.db)

print("----------------------------")
for batch in range(batches_count):

    # Sample a batch
    indices = np.random.randint(0, 4, batch_size)

    batch_X = X
    batch_Y = Y

    # Forward
    pred = forward(NN, batch_X)

    # Loss
    l = loss.calculate(pred, batch_Y)
    dl = loss.gradient()

    # Backward
    grad = dl

    for layer in reversed(NN):
        grad = layer.backward(grad)

    # Inspect gradients HERE
    # for i, layer in enumerate(NN):
    #     if isinstance(layer, Dense):
    #         print(f"Layer {i}")
    #         print("Weight gradient:", layer.dw)
    #         print("Bias gradient:", layer.db)

    # Update weights
    for layer in NN:
        if isinstance(layer, Dense):
            layer.apply(0.5)

    # if batch % 10 == 0:
    #     print(f"Batch: {batch} | Loss: {l}")


print("--------AFTER----------")

# Inspect gradients HERE
for i, layer in enumerate(NN):
    if isinstance(layer, Dense):
        print(f"Layer {i}")
        print("Weight gradient:", layer.dw)
        print("Bias gradient:", layer.db)

        
for i, sample in enumerate(X):
    pred = forward(NN, sample)
    print(f"X={sample} | Y={pred} | expected={Y[i]}")