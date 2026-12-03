"""MLP 学习参数的实现（纯 NumPy，无深度学习框架）。

包含：前向传播、反向传播、SGD / Adam 参数更新、训练记录、决策边界预测。
作业主题：第二篇第 15 节 —— MLP 学习参数的实现和可视化。
"""

import numpy as np


# ---------- 激活函数及其导数（导数用激活值表示，便于反向传播） ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def dsigmoid(a):
    return a * (1.0 - a)


def tanh(z):
    return np.tanh(z)


def dtanh(a):
    return 1.0 - a ** 2


def relu(z):
    return np.maximum(0.0, z)


def drelu(a):
    return (a > 0).astype(float)


ACTIVATIONS = {
    "sigmoid": (sigmoid, dsigmoid),
    "tanh": (tanh, dtanh),
    "relu": (relu, drelu),
}


class MLP:
    """全连接多层感知机，二分类输出层为 sigmoid + BCE 损失。"""

    def __init__(self, sizes, activation="tanh", lr=0.05,
                 optimizer="adam", seed=42, l2=0.0):
        if len(sizes) < 2:
            raise ValueError("sizes 至少包含输入层与输出层")
        self.sizes = list(sizes)
        self.activation = activation
        self.lr = lr
        self.optimizer = optimizer
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self.act, self.dact = ACTIVATIONS[activation]

        # 初始化：Xavier / Glorot 均匀分布，避免梯度过早消失或爆炸
        self.W = []
        self.b = []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.W.append(self.rng.uniform(-limit, limit, (fan_out, fan_in)))
            self.b.append(np.zeros((fan_out, 1)))

        self._mW = [np.zeros_like(w) for w in self.W]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(b) for b in self.b]
        self._vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    # ---------- 前向传播 ----------
    def forward(self, X):
        """返回 (输出, 各层激活值列表)；acts[0] 为输入，acts[-1] 为输出。"""
        a = X.T if X.ndim == 2 and X.shape[1] == self.sizes[0] else X
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        acts = [a]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ acts[-1] + b
            acts.append(sigmoid(z) if i == len(self.W) - 1 else self.act(z))
        return acts[-1], acts

    def predict_proba(self, X):
        return self.forward(X)[0].ravel()

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    # ---------- 反向传播 ----------
    def backward(self, X, y, acts):
        m = X.shape[0]
        y = np.asarray(y).ravel().reshape(1, -1)
        L = len(self.W)
        delta = (acts[L] - y) / m          # BCE + sigmoid 的简洁梯度形式
        gradW = [None] * L
        gradb = [None] * L

        for l in range(L, 0, -1):
            gradW[l - 1] = delta @ acts[l - 1].T
            gradb[l - 1] = np.sum(delta, axis=1, keepdims=True)
            if self.l2:
                gradW[l - 1] += self.l2 * self.W[l - 1] / m
            if l > 1:
                delta = (self.W[l - 1].T @ delta) * self.dact(acts[l - 1])
        return gradW, gradb

    # ---------- 参数更新 ----------
    def _update(self, gradW, gradb):
        self.t += 1
        if self.optimizer == "sgd":
            for i in range(len(self.W)):
                self.W[i] -= self.lr * gradW[i]
                self.b[i] -= self.lr * gradb[i]
            return
        if self.optimizer != "adam":
            raise ValueError("optimizer 仅支持 sgd 或 adam")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.W)):
            self._mW[i] = beta1 * self._mW[i] + (1 - beta1) * gradW[i]
            self._vW[i] = beta2 * self._vW[i] + (1 - beta2) * gradW[i] ** 2
            mhat = self._mW[i] / (1 - beta1 ** self.t)
            vhat = self._vW[i] / (1 - beta2 ** self.t)
            self.W[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)

            self._mb[i] = beta1 * self._mb[i] + (1 - beta1) * gradb[i]
            self._vb[i] = beta2 * self._vb[i] + (1 - beta2) * gradb[i] ** 2
            mhat = self._mb[i] / (1 - beta1 ** self.t)
            vhat = self._vb[i] / (1 - beta2 ** self.t)
            self.b[i] -= self.lr * mhat / (np.sqrt(vhat) + eps)

    # ---------- 训练 ----------
    def fit(self, X, y, epochs=500, batch_size=None, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        n = X.shape[0]
        batch_size = batch_size or n
        history = {"loss": [], "acc": [], "W1": [], "W2": []}

        for epoch in range(epochs):
            idx = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                bi = idx[start:start + batch_size]
                _, acts = self.forward(X[bi])
                gradW, gradb = self.backward(X[bi], y[bi], acts)
                self._update(gradW, gradb)

            prob, _ = self.forward(X)
            p = prob.ravel()
            yy = y.ravel()
            loss = -np.mean(yy * np.log(p + 1e-9) +
                            (1 - yy) * np.log(1 - p + 1e-9))
            acc = np.mean(((prob.ravel() >= 0.5).astype(float)) == y.ravel())
            history["loss"].append(float(loss))
            history["acc"].append(float(acc))
            history["W1"].append(self.W[0].copy())
            history["W2"].append(self.W[-1].copy())
            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                print(f"epoch {epoch:4d}  loss={loss:.4f}  acc={acc:.3f}")
        return history


# ---------- 数据生成 ----------
def make_xor(n_per_cluster=100, noise=0.12, seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.3, 0.3], [0.7, 0.7], [0.3, 0.7], [0.7, 0.3]])
    y = np.array([0, 0, 1, 1])
    X = np.vstack([rng.normal(c, noise, (n_per_cluster, 2)) for c in centers])
    y = np.repeat(y, n_per_cluster)
    return X, y


def make_moons(n_per_cluster=120, noise=0.14, seed=2):
    rng = np.random.default_rng(seed)
    theta = np.linspace(0, np.pi, n_per_cluster)
    upper = np.column_stack([np.cos(theta), np.sin(theta)])
    lower = np.column_stack([1 - np.cos(theta), -0.35 - np.sin(theta)])
    X = np.vstack([upper, lower]) + rng.normal(0, noise, (2 * n_per_cluster, 2))
    y = np.r_[np.zeros(n_per_cluster), np.ones(n_per_cluster)]
    return X, y


def decision_grid(model, xlim=(-1.5, 2.0), ylim=(-1.5, 1.5), resolution=120):
    xs = np.linspace(*xlim, resolution)
    ys = np.linspace(*ylim, resolution)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    zz = model.predict_proba(grid).reshape(xx.shape)
    return xx, yy, zz
