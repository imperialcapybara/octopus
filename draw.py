"""Draw a digit with the mouse and let the saved network recognize it.

Run:  python main.py    (once, to create model.npz)
      python draw.py
"""
import os
import sys
import tkinter as tk

import numpy as np

from main import MODEL_PATH, Network

SIZE = 280   # drawing area in pixels
BRUSH = 11   # brush radius in pixels


def paint(image, x0, y0, x1, y1):
    """Draw a thick, soft-edged line from (x0, y0) to (x1, y1) into the array."""
    ys, xs = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    t = 0 if length2 == 0 else np.clip(((xs - x0) * dx + (ys - y0) * dy) / length2, 0, 1)
    distance = np.hypot(xs - x0 - t * dx, ys - y0 - t * dy)
    np.maximum(image, np.clip(BRUSH + 0.5 - distance, 0, 1), out=image)


def resize_matrix(old, new):
    """Weights that resize a length-`old` axis to length `new` by area averaging."""
    edges = np.linspace(0, old, new + 1)
    pixels = np.arange(old)
    overlap = (np.minimum(edges[1:, None], pixels + 1)
               - np.maximum(edges[:-1, None], pixels))
    overlap = np.clip(overlap, 0, None)
    return overlap / overlap.sum(axis=1, keepdims=True)


def preprocess(image):
    """Turn a drawing into a 28x28 MNIST-style image, or None if it is blank."""
    rows, cols = np.nonzero(image > 0.05)
    if len(rows) == 0:
        return None
    # 1. Crop to the ink
    crop = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    # 2. Scale so the longer side is 20 pixels, keeping the shape
    h, w = crop.shape
    scale = 20 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = resize_matrix(h, nh) @ crop @ resize_matrix(w, nw).T
    # 3. Place on 28x28 with the center of mass in the middle
    ys, xs = np.mgrid[0:nh, 0:nw]
    total = small.sum()
    top = int(np.clip(round(float(13.5 - (ys * small).sum() / total)), 0, 28 - nh))
    left = int(np.clip(round(float(13.5 - (xs * small).sum() / total)), 0, 28 - nw))
    result = np.zeros((28, 28), np.float32)
    result[top:top + nh, left:left + nw] = small
    return result


class App:
    def __init__(self, root, net):
        self.net = net
        root.title("Draw a digit")
        root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=SIZE, height=SIZE, bg="black",
                                cursor="crosshair", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=10, pady=10)
        self.chart = tk.Canvas(root, width=260, height=SIZE, bg="white",
                               highlightthickness=0)
        self.chart.grid(row=0, column=1, padx=(0, 10), pady=10)
        self.result = tk.Label(root, font=("Arial", 16))
        self.result.grid(row=1, column=0, columnspan=2)
        tk.Button(root, text="Clear (C)", command=self.clear).grid(
            row=2, column=0, columnspan=2, pady=(5, 10))

        self.canvas.bind("<ButtonPress-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", lambda event: self.predict())
        root.bind("c", lambda event: self.clear())
        self.clear()

    def start(self, event):
        self.last = (event.x, event.y)
        self.move(event)

    def move(self, event):
        x0, y0 = self.last
        self.canvas.create_line(x0, y0, event.x, event.y, fill="white",
                                width=2 * BRUSH, capstyle=tk.ROUND)
        # A single click has zero length, which Tk may not draw, so add a dot
        self.canvas.create_oval(event.x - BRUSH, event.y - BRUSH,
                                event.x + BRUSH, event.y + BRUSH,
                                fill="white", outline="")
        paint(self.image, x0, y0, event.x, event.y)
        self.last = (event.x, event.y)

    def clear(self):
        self.image = np.zeros((SIZE, SIZE), np.float32)
        self.canvas.delete("all")
        self.show(np.zeros(10))
        self.result.config(text="Draw a digit from 0 to 9")

    def predict(self):
        digit = preprocess(self.image)
        if digit is None:
            return
        probs = self.net.forward(digit.reshape(1, 784))[1][0]
        best = int(probs.argmax())
        self.show(probs)
        self.result.config(text=f"I think it's a {best} ({probs[best]:.1%})")

    def show(self, probs):
        self.chart.delete("all")
        for d, p in enumerate(probs):
            y = 10 + d * 26
            self.chart.create_text(15, y + 9, text=str(d))
            self.chart.create_rectangle(30, y, 30 + 170 * float(p), y + 18,
                                        fill="steelblue", outline="")
            self.chart.create_text(230, y + 9, text=f"{p:.1%}")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"{MODEL_PATH} not found. Run 'python main.py' first.")
    root = tk.Tk()
    App(root, Network.load(MODEL_PATH))
    root.mainloop()