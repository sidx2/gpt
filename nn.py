import numpy as np
from abc import ABC, abstractmethod


class Layer(ABC):
    @abstractmethod
    def forward(self, X):
        pass

    @abstractmethod
    def backward(self, dY):
        pass

    @abstractmethod
    def apply(self, batch_size):
        pass
    pass


class Softmax(Layer):
    def __init__(self):
        self.softmax_out = None

    def forward(self, inputs):
        max_logits = np.exp(inputs, axis=-1, keepdims=True)
        exp_x = inputs - max_logits
        softmax_out = exp_x / np.sum(exp_x)
        self.softmax_out = softmax_out

        return softmax_out

    def backward():
        pass

class Embedding:
    def __init__(self, vocab_size, embedding_dim):
        self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.02
        self.inputs = None

        self.grad_embeddings = np.zeros(self.embeddings.shape)

    def forward(self, input):
        self.inputs = input
        return self.embeddings[input]

    def backward():
        pass

class _CrossEntropyWithSoftmax:
    def __init__(self):
        self.lse = None
        self.logits_flat = None
        self.labels_flat = None

    def forward(self, logits, labels):
        assert len(logits.shape) == 3
        B, T, V = logits.shape

        logits_flat = np.reshape(logits, ((B*T), V))
        labels_flat = np.reshape(labels, (B*T))

        max_float = np.max(logits_flat, axis=1, keepdims=True)
        diff = logits_flat - max_float

        lse = max_float + np.log(np.sum(np.exp(diff), axis=-1, keepdims=True))
        log_softmax = np.expand_dims(logits_flat[np.arange(B*T), labels_flat], axis=-1) - lse

        self.lse = lse
        self.logits_flat = logits_flat
        self.labels_flat = labels_flat
        self.B = B
        self.V = V
        self.T = T

        return -np.sum(log_softmax) / logits_flat.shape[0]

def softmax(X):
    m = np.max(X)
    expo = np.exp(X-m)
    return expo / np.sum(expo)

def d_softmax(X):
    S = softmax(X)
    return np.diag(S) - np.outer(S, S)

def d_softmax(A, G):
    return A * (
        G - np.sum(G * A, axis=-1, keepdims=True)
    )

class CrossEntropyWithSoftmax:
    def forward(self, inputs, expected):
        self.inputs = inputs
        self.expected = expected
        self.m = np.max(inputs)
        x = inputs[np.argmax(expected)]

        return -(x - self.m) + np.log(np.sum(np.exp(inputs - self.m)))

    def backward(self):
        return softmax(self.inputs) - self.expected

class Dense:
    def __init__(self, n, m):
        self.W = np.random.rand(n, m) * 0.5
        self.B = np.random.rand(1, m)

        self.X = None
        self.Y = None

        self.dw = np.zeros((n, m))
        self.db = np.zeros((1, m))

        self.lr = 1e-4

    def forward(self, X):
        self.X = X
        self.Y = (X @ self.W) + self.B

        return self.Y

    def backward(self, dY):
        self.dw += self.X.T @ dY
        self.db += np.sum(
            dY,
            axis=0,
            keepdims=True
        )

        return dY @ self.W.T

    def apply(self, lr):
        self.W -= (self.dw) * lr
        self.B -= (self.db) * lr

        self.dw.fill(0)
        self.db.fill(0)


class Sigmoid:
    def __init__(self):
        pass

    def forward(self, X):
        self.output = 1 / (1 + np.exp(-X))
        return self.output

    def backward(self, dY):
        return dY * (self.output * (1 - self.output))

    def apply(self, dY):
        pass


class MSE:
    def calculate(self, pred, target):
        self.pred = pred
        self.target = target

        return np.mean((pred - target) ** 2)

    def gradient(self):
        return 2 * (self.pred - self.target) / self.pred.size


class Attention:
    def __init__(self, context_length, embedding_dims, heads_count):
        assert embedding_dims % heads_count == 0

        self.context_length = context_length
        self.embedding_dims = embedding_dims
        self.heads_count = heads_count
        self.head_dim = embedding_dims // heads_count

        E = embedding_dims

        self.Wq = np.random.randn(E, E) * 0.02
        self.Wk = np.random.randn(E, E) * 0.02
        self.Wv = np.random.randn(E, E) * 0.02
        self.Wo = np.random.randn(E, E) * 0.02

        self.M = np.triu(
            np.full((context_length, context_length), -np.inf),
            k=1
        )

    def split_heads(self, x):
        T = x.shape[0]

        return x.reshape(
            T, self.heads_count, self.head_dim
        ).transpose(1, 0, 2)

    def merge_heads(self, x):
        # (H, T, D) -> (T, E)
        H, T, D = x.shape

        return x.transpose(1, 0, 2).reshape(
            T, H * D
        )

    def forward(self, X):
        self.X = X

        # Linear projections
        self.Q = self.split_heads(X @ self.Wq)
        self.K = self.split_heads(X @ self.Wk)
        self.V = self.split_heads(X @ self.Wv)

        # Attention scores for every head
        scale = np.sqrt(self.head_dim)

        self.S = (
            self.Q @ self.K.transpose(0, 2, 1)
        ) / scale

        self.A = softmax(self.S + self.M, axis=-1)

        # Attention output for every head
        self.O = self.A @ self.V

        # Concatenate heads
        self.C = self.merge_heads(self.O)

        # Output projection
        self.Y = self.C @ self.Wo

        return self.Y

    def backward(self, G):
        # Backprop through output projection
        dWo = self.C.T @ G
        dC = G @ self.Wo.T

        # Split gradient into heads
        dO = self.split_heads(dC)

        # Backprop through O = A @ V
        dA = (
            dO @ self.V.transpose(0, 2, 1)
        )

        dV = (
            self.A.transpose(0, 2, 1) @ dO
        )

        # Backprop through softmax
        dS = self.A * (
            dA - np.sum(
                dA * self.A,
                axis=-1,
                keepdims=True
            )
        )

        # Backprop through Q @ K.T / sqrt(D)
        scale = np.sqrt(self.head_dim)

        dQ = (dS @ self.K) / scale

        dK = (
            dS.transpose(0, 2, 1) @ self.Q
        ) / scale

        # Merge head gradients
        dQ = self.merge_heads(dQ)
        dK = self.merge_heads(dK)
        dV = self.merge_heads(dV)

        # Backprop through linear projections
        self.dWo = dWo
        self.dWq = self.X.T @ dQ
        self.dWk = self.X.T @ dK
        self.dWv = self.X.T @ dV

        dX = (
            dQ @ self.Wq.T +
            dK @ self.Wk.T +
            dV @ self.Wv.T
        )

        return dX
