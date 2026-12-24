"""复算两套模型的逐类分数及同一测试样本上的配对结果。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import write_csv


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [(int(r["test_index"]), int(r["true"]), int(r["predicted"])) for r in csv.DictReader(source)]
    data = np.array(sorted(rows), dtype=np.int64)
    if (data.shape != (10_000, 3) or not np.array_equal(data[:, 0], np.arange(10_000))
            or np.any((data[:, 1:] < 0) | (data[:, 1:] > 9))):
        raise ValueError(f"预测文件须含 10,000 条唯一测试索引及 0–9 的标签：{path}")
    return data[:, 1], data[:, 2]


def summarize(truth, predictions):
    matrix = np.bincount(truth * 10 + predictions, minlength=100).reshape(10, 10)
    tp = matrix.diagonal()
    support = matrix.sum(axis=1)
    errors = support - tp
    wrong = int(errors.sum())
    pairs = sorted(
        ((int(matrix[a, b]), a, b) for a in range(10) for b in range(10) if a != b and matrix[a, b]),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    metrics = dict(correct=len(truth) - wrong, errors=wrong, error_rate=wrong / len(truth),
                   accuracy=(len(truth) - wrong) / len(truth),
                   macro_f1=float((2 * tp / (support + matrix.sum(axis=0))).mean()),
                   top_errors=[dict(true=a, predicted=b, count=n) for n, a, b in pairs[:5]])
    return matrix, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lenet-predictions", type=Path, required=True)
    parser.add_argument("--resnet-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth, le = read_predictions(args.lenet_predictions)
    other_truth, re = read_predictions(args.resnet_predictions)
    if not np.array_equal(truth, other_truth):
        raise ValueError("两份预测文件的真值标签在测试索引上不一致")
    base_matrix, le_metrics = summarize(truth, le)
    new_matrix, re_metrics = summarize(truth, re)
    le_ok = le == truth
    re_ok = re == truth
    paired = dict(both_correct=int((le_ok & re_ok).sum()),
                  only_lenet_correct=int((le_ok & ~re_ok).sum()),
                  only_resnet_correct=int((~le_ok & re_ok).sum()),
                  both_wrong=int((~le_ok & ~re_ok).sum()))
    summary = dict(total=len(truth), lenet5=le_metrics, resnet18=re_metrics, paired=paired,
                   net_errors_reduced=le_metrics["errors"] - re_metrics["errors"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "对照汇总.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    support = base_matrix.sum(axis=1)
    base_errors = support - base_matrix.diagonal()
    new_errors = support - new_matrix.diagonal()
    rows = [dict(true=i, total=int(support[i]), lenet_errors=int(base_errors[i]),
                 resnet_errors=int(new_errors[i]), net_reduced=int(base_errors[i] - new_errors[i]))
            for i in range(10)]
    write_csv(args.output / "逐类对照.csv", list(rows[0]), rows)
    write_csv(args.output / "预测分歧.csv", ["test_index", "true", "lenet_predicted", "resnet_predicted"],
              (dict(test_index=i, true=int(truth[i]), lenet_predicted=int(le[i]), resnet_predicted=int(re[i]))
               for i in np.flatnonzero(le != re)))

    x = np.arange(10)
    fig, ax = plt.subplots(figsize=(8.6, 3.6), layout="constrained")
    ax.bar(x - .18, base_errors, .36, label="LeNet-5", color="#315F78")
    ax.bar(x + .18, new_errors, .36, label="ResNet-18 (MNIST)", color="#BE713C")
    ax.set(xlabel="True digit", ylabel="Misclassified samples", xticks=x)
    ax.legend(frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(args.output / "类别错分对照.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
