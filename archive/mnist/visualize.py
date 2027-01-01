"""Load the saved model and show its predictions on MNIST test images.

Run:  python main.py        (once, to train and create model.npz)
      python visualize.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from main import MODEL_PATH, Network, load

if not os.path.exists(MODEL_PATH):
    sys.exit(f"{MODEL_PATH} not found. Run 'python main.py' first.")

net = Network.load(MODEL_PATH)

# Load test images and labels
images = load("t10k-images-idx3", 16).reshape(-1, 28, 28)
labels = load("t10k-labels-idx1", 8)

# The network expects flat rows of 784 values between 0 and 1, as in training
x = images[:10].reshape(-1, 784).astype(np.float32) / 255.0
probs = net.forward(x)[1]
predictions = probs.argmax(axis=1)

# Each image sits above a chart of its confidence for digits 0-9
# Small enough for a laptop screen; "constrained" re-fits the charts on resize
plt.rcParams.update({"font.size": 8})
fig, axes = plt.subplots(4, 5, figsize=(10, 6), layout="constrained",
                         gridspec_kw={"height_ratios": [2, 1, 2, 1]})
digits = np.arange(10)

for i in range(10):
    row, col = divmod(i, 5)
    image_ax, bar_ax = axes[2 * row, col], axes[2 * row + 1, col]
    p, guess, truth = probs[i], predictions[i], labels[i]

    image_ax.imshow(images[i], cmap="gray")
    image_ax.set_title(f"Predicted: {guess} ({p[guess]:.1%})\nCorrect: {truth}",
                       color="green" if guess == truth else "red")
    image_ax.axis("off")

    bar_ax.bar(digits, p * 100, color="steelblue")
    bar_ax.set_xticks(digits)
    bar_ax.set_ylim(0, 100)
    bar_ax.set_ylabel("%" if col == 0 else "")

    print(f"image {i}: predicted {guess}, correct {truth} | "
          + "  ".join(f"{d}:{v:.1%}" for d, v in enumerate(p)))

plt.show()