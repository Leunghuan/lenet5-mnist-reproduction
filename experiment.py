"""训练、评估和结果导出；实验顺序和超参数在同目录的 Notebook 中定义。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from lenet5 import discriminative_loss


def write_csv(path, fields, rows):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def train_epoch(model, images, labels, indices, optimizer, batch_size, seed, background):
    model.train()
    generator = torch.Generator(device=indices.device).manual_seed(seed)
    order = indices[torch.randperm(len(indices), device=indices.device, generator=generator)]
    loss_total = torch.zeros((), device=indices.device)
    hits = torch.zeros((), dtype=torch.long, device=indices.device)
    for batch in order.split(batch_size):
        target = labels[batch]
        optimizer.zero_grad(set_to_none=True)
        distances = model(images[batch])
        loss = discriminative_loss(distances, target, background)
        loss.backward()
        optimizer.step()
        loss_total += loss.detach() * len(batch)
        hits += distances.detach().argmin(1).eq(target).sum()
    return loss_total.item() / len(order), hits.item() / len(order)


@torch.inference_mode()
def validation_score(model, images, labels, indices, background):
    model.eval()
    hits = 0
    loss_total = 0.0
    for batch in indices.split(512):
        distances = model(images[batch])
        hits += distances.argmin(1).eq(labels[batch]).sum().item()
        loss_total += discriminative_loss(distances, labels[batch], background).item() * len(batch)
    return loss_total / len(indices), hits / len(indices)


@torch.inference_mode()
def predict(model, images):
    model.eval()
    # 按测试集原始顺序预测，保留索引与原图的一对一关系。
    return torch.cat([model(batch).argmin(1).cpu() for batch in images.split(512)])


def plot_preprocessing(raw, prepared, sample_id, label):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), layout="constrained")
    axes[0].imshow(raw.cpu(), vmin=0, vmax=255, cmap="gray", interpolation="nearest")
    axes[1].imshow(prepared.squeeze().cpu(), vmin=-0.1, vmax=1.175, cmap="gray", interpolation="nearest")
    for ax, title in zip(axes, ["MNIST original | 28 x 28", "LeNet-5 input | 32 x 32"]):
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"Training image #{sample_id}  /  true digit {label}", fontsize=11)
    return fig


def plot_training(history):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.1), layout="constrained")
    for ax, key, title in zip(axes, ["loss", "accuracy"], ["Training loss", "Training accuracy (%)"]):
        values = [row[key] * (100 if key == "accuracy" else 1) for row in history]
        ax.plot(epochs, values, marker="o", ms=3, lw=1.6, color="#1c5972")
        ax.set(xlabel="Epoch", ylabel=title, xticks=[1, 5, 10, 15, 20])
        ax.grid(alpha=0.25)
    return fig


def plot_confusion(matrix):
    fig, ax = plt.subplots(figsize=(6.1, 5.0), layout="constrained")
    peak = int(matrix.max())
    shown = np.ma.masked_equal(matrix, 0)
    plot = ax.imshow(shown, cmap="Blues", norm=LogNorm(vmin=1, vmax=peak))
    fig.colorbar(plot, ax=ax, label="Sample count (log scale)", shrink=0.82)
    for actual in range(10):
        for predicted in range(10):
            value = int(matrix[actual, predicted])
            color = "white" if value > np.sqrt(peak) else "#233640"
            ax.text(predicted, actual, str(value), ha="center", va="center", color=color, fontsize=8)
    ax.set(xlabel="Predicted digit", ylabel="True digit", xticks=range(10), yticks=range(10))
    return fig


def export_error_examples(raw, labels, predictions, matrix, output_dir):
    # 按计数降序、再按类别编号排序。每个方向取索引最小的错例，避免手挑样本。
    pairs = [(int(matrix[a, b]), a, b) for a in range(10) for b in range(10)
             if a != b and matrix[a, b] > 0]
    top_pairs = sorted(pairs, key=lambda p: (-p[0], p[1], p[2]))[:3]
    records = []
    if not top_pairs:
        return top_pairs, records
    fig, axes = plt.subplots(len(top_pairs), 4, figsize=(8.6, 2.1 * len(top_pairs)),
                             squeeze=False, layout="constrained")
    for row, (count, actual, predicted) in enumerate(top_pairs):
        wrong = np.flatnonzero((labels == actual) & (predictions == predicted))[:3]
        correct = np.flatnonzero((labels == actual) & (predictions == actual))[:1]
        items = list(zip(wrong, [0, 1, 2])) + list(zip(correct, [3]))
        for ax in axes[row]:
            ax.axis("off")
        for index, col in items:
            ax = axes[row, col]
            ax.imshow(raw[int(index)], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            pred = int(predictions[index])
            role = "correct" if col == 3 else "error"
            ax.set_title(f"#{index}   {actual} -> {pred}\n{role}", fontsize=9)
            records.append({"pair": f"{actual}->{predicted}", "pair_count": count,
                            "role": role, "test_index": int(index), "true": actual, "predicted": pred})
    fig.savefig(output_dir / "错例与同类正确样本.png", dpi=180)
    plt.close(fig)
    return top_pairs, records
