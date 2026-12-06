from nn import * 

X = np.array([2.0, 1.0, 0.0])

print(softmax(X))
print(d_softmax(X, None))