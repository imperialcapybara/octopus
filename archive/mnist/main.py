"""A neural network from scratch (NumPy only), benchmarked on MNIST.

Run:  pip install numpy  &&  python main.py
Benchmarks every stage, then saves the last network to model.npz.
"""
import gzip
import os
import time
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
MODEL_PATH = "model.npz"


def load(name, offset):
    path = name + "-ubyte.gz"
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL + path, path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load_mnist():
    def images(n):
        return load(n, 16).reshape(-1, 784).astype(np.float32) / 255.0

    return (images("train-images-idx3"), load("train-labels-idx1", 8),
            images("t10k-images-idx3"), load("t10k-labels-idx1", 8))


class Network:
    def __init__(self, sizes, activation="relu", seed=0):
        self.sizes = list(sizes)
        self.rng = np.random.default_rng(seed)
        self.activation = activation
        gain = 2.0 if activation == "relu" else 1.0  # He / Xavier-style
        self.W = [(self.rng.standard_normal((i, o)) * np.sqrt(gain / i)).astype(np.float32)
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, np.float32) for o in sizes[1:]]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    def save(self, path=MODEL_PATH):
        """Write architecture, activation, weights and biases to an .npz file."""
        arrays = {"sizes": np.array(self.sizes), "activation": np.array(self.activation)}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            arrays[f"W{i}"] = W
            arrays[f"b{i}"] = b
        with open(path, "wb") as f:  # keeps the exact file name given
            np.savez(f, **arrays, allow_pickle=False)

    @classmethod
    def load(cls, path=MODEL_PATH):
        """Rebuild a saved network. No training needed."""
        with np.load(path, allow_pickle=False) as saved:
            net = cls(saved["sizes"].tolist(), str(saved["activation"]))
            net.W = [saved[f"W{i}"] for i in range(len(net.W))]
            net.b = [saved[f"b{i}"] for i in range(len(net.b))]
        return net

    def act(self, z):
        if self.activation == "relu":
            return np.maximum(z, 0)
        return 1 / (1 + np.exp(-z))

    def act_grad(self, a):  # derivative, written in terms of the output a
        if self.activation == "relu":
            return (a > 0).astype(np.float32)
        return a * (1 - a)

    def forward(self, x):
        layers = [x]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            layers.append(self.act(layers[-1] @ W + b))
        z = layers[-1] @ self.W[-1] + self.b[-1]
        z -= z.max(axis=1, keepdims=True)  # avoid overflow in exp
        p = np.exp(z)
        return layers, p / p.sum(axis=1, keepdims=True)

    def backward(self, layers, probs, y):
        delta = probs.copy()
        delta[np.arange(len(y)), y] -= 1  # softmax + cross-entropy gradient
        delta /= len(y)
        gW = [np.empty_like(w) for w in self.W]
        gb = [np.empty_like(b) for b in self.b]
        for i in reversed(range(len(self.W))):
            gW[i] = layers[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i:
                delta = (delta @ self.W[i].T) * self.act_grad(layers[i])
        return gW, gb

    def step(self, gW, gb, lr, momentum):
        for i in range(len(self.W)):
            self.vW[i] = momentum * self.vW[i] - lr * gW[i]
            self.vb[i] = momentum * self.vb[i] - lr * gb[i]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    def accuracy(self, x, y):
        return (self.forward(x)[1].argmax(axis=1) == y).mean()


def shift(batch, rng):
    """Augmentation: nudge the batch up to 2 pixels in each direction."""
    dy, dx = rng.integers(-2, 3, size=2)
    img = batch.reshape(-1, 28, 28)
    return np.roll(img, (dy, dx), axis=(1, 2)).reshape(-1, 784)


def train(name, net, data, epochs=10, lr=0.1, momentum=0.0, augment=False):
    x, y, xt, yt = data
    start = time.perf_counter()
    first = None
    for epoch in range(epochs):
        order = net.rng.permutation(len(x))
        rate = lr * (0.85 ** epoch)
        for s in range(0, len(x), 64):
            idx = order[s:s + 64]
            xb = shift(x[idx], net.rng) if augment else x[idx]
            layers, probs = net.forward(xb)
            net.step(*net.backward(layers, probs, y[idx]), rate, momentum)
        if epoch == 0:
            first = net.accuracy(xt, yt)
    if first is None:
        raise ValueError("epochs must be at least 1")
    seconds = time.perf_counter() - start
    params = sum(w.size for w in net.W) + sum(b.size for b in net.b)
    print(f"{name:32s} params={params:>7,}  epoch1={first:.2%}  "
          f"final={net.accuracy(xt, yt):.2%}  time={seconds:.0f}s", flush=True)
    return net


def gradient_check():
    """Compare backprop against finite differences on a tiny network."""
    net = Network([5, 4, 3], "sigmoid")
    net.W = [w.astype(np.float64) for w in net.W]
    x = np.random.default_rng(1).random((6, 5))
    y = np.array([0, 1, 2, 0, 1, 2])

    def loss():
        return -np.log(net.forward(x)[1][np.arange(6), y]).mean()

    grads = net.backward(*net.forward(x), y)[0]
    worst = 0.0
    for W, g in zip(net.W, grads):
        for i in np.ndindex(W.shape):
            old = W[i]
            W[i] = old + 1e-5
            up = loss()
            W[i] = old - 1e-5
            down = loss()
            W[i] = old
            worst = max(worst, abs((up - down) / 2e-5 - g[i]))
    print(f"gradient check, largest error: {worst:.1e}")


if __name__ == "__main__":
    gradient_check()
    data = load_mnist()
    print(f"{'0. untrained':32s} final={Network([784, 10]).accuracy(data[2], data[3]):.2%}")
    train("1. no hidden layer", Network([784, 10]), data)
    train("2. 128 sigmoid", Network([784, 128, 10], "sigmoid"), data)
    train("3. 128 ReLU", Network([784, 128, 10]), data)
    train("4. 128 ReLU + momentum", Network([784, 128, 10]), data, lr=0.05, momentum=0.9)
    train("5. 256-128 ReLU + momentum", Network([784, 256, 128, 10]), data, lr=0.05, momentum=0.9)
    best = train("6. same + shifted images", Network([784, 256, 128, 10]), data,
          epochs=20, lr=0.05, momentum=0.9, augment=True)
    best.save()
    reloaded = Network.load()
    print(f"saved {MODEL_PATH}; reloaded accuracy={reloaded.accuracy(data[2], data[3]):.2%}")