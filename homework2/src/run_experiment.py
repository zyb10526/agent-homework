"""运行 MLP 参数学习实验并生成网页所需的可视化图片。

运行: python src/run_experiment.py
输出: ../assets/figures/*.png
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from mlp import MLP, make_xor, make_moons, decision_grid  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "figures"))
os.makedirs(OUT, exist_ok=True)


def plot_loss(histories, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)
    colors = {"XOR": "#d1495b", "双月": "#2a6f97"}
    for name, h in histories.items():
        ax.plot(h["loss"], label=f"{name} 损失", color=colors[name], lw=2)
        ax.plot(h["acc"], label=f"{name} 准确率", color=colors[name], lw=1.2, ls="--", alpha=0.75)
    ax.set_xlabel("训练轮次 epoch")
    ax.set_ylabel("损失 / 准确率")
    ax.set_title("MLP 参数学习过程：损失下降与准确率上升")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_boundary(ax, X, y, model, title):
    xx, yy, zz = decision_grid(model)
    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.75)
    ax.contour(xx, yy, zz, levels=[0.5], colors="#222", linewidths=1.6)
    for cls, color, marker in [(0, "#2a6f97", "o"), (1, "#d1495b", "^")]:
        pts = X[y == cls]
        ax.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker,
                   edgecolors="white", linewidths=0.5, s=26, label=f"类别 {cls}")
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(fontsize=8)


def plot_decision(models, datasets, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=120)
    for ax, (name, model, (X, y)) in zip(axes, zip(
            ["XOR（2-8-8-1）", "双月（2-8-8-1）"], models, datasets)):
        plot_boundary(ax, X, y, model, f"{name} 决策边界")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_weights(models, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), dpi=120)
    for row, (name, model) in enumerate(models):
        for col, (W, label) in enumerate([(model.W[0], "输入层 → 隐藏层1"),
                                          (model.W[1], "隐藏层1 → 隐藏层2")]):
            im = axes[row, col].imshow(W, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            axes[row, col].set_title(f"{name}：{label}")
            axes[row, col].set_xlabel("输入神经元")
            axes[row, col].set_ylabel("输出神经元")
            fig.colorbar(im, ax=axes[row, col], shrink=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    datasets = [make_xor(), make_moons()]
    models = []
    histories = {}
    summary = {}

    for name, (X, y) in zip(["XOR", "双月"], datasets):
        model = MLP([2, 8, 8, 1], activation="tanh", lr=0.03,
                    optimizer="adam", seed=42)
        hist = model.fit(X, y, epochs=600, verbose=True)
        models.append(model)
        histories[name] = hist
        summary[name] = {
            "final_loss": round(hist["loss"][-1], 4),
            "final_accuracy": round(hist["acc"][-1], 4),
            "initial_loss": round(hist["loss"][0], 4),
            "epochs": len(hist["loss"]),
            "parameters": int(sum(w.size for w in model.W) + sum(b.size for b in model.b)),
        }

    plot_loss(histories, os.path.join(OUT, "loss_curve.png"))
    plot_decision(models, datasets, os.path.join(OUT, "decision_boundary.png"))
    plot_weights([("XOR", models[0]), ("双月", models[1])],
                 os.path.join(OUT, "weight_heatmap.png"))

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n实验结果:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
