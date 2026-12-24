"""在相同的 MNIST 划分上从头训练适配的 ResNet-18。"""
import argparse
import hashlib
import json
import math
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST
from torchvision.models import resnet18

from experiment import export_error_examples, plot_confusion, plot_training, write_csv
from lenet5 import preprocess


def make_model(seed, device):
    torch.manual_seed(seed)
    model = resnet18(weights=None, num_classes=10)
    # 保留四组残差块，使用 3×3 单通道步幅 2 卷积，去掉初始最大池化。
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1, bias=False)
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
    model.maxpool = nn.Identity()
    return model.to(device=device, memory_format=torch.channels_last)


def train_epoch(model, images, labels, indices, optimizer, scaler, batch_size, seed):
    model.train()
    device = images.device
    generator = torch.Generator(device=device).manual_seed(seed)
    order = indices[torch.randperm(len(indices), generator=generator, device=device)]
    hits = torch.zeros((), dtype=torch.long, device=device)
    loss_total = torch.zeros((), device=device)
    for batch in order.split(batch_size):
        targets = labels[batch]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(images[batch])
            loss = F.cross_entropy(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        hits += logits.detach().argmax(1).eq(targets).sum()
        loss_total += loss.detach() * len(batch)
    loss = loss_total.item() / len(order)
    if not math.isfinite(loss):
        raise FloatingPointError("训练损失非有限值")
    return loss, hits.item() / len(order)


@torch.inference_mode()
def evaluate(model, images, labels, indices, batch_size):
    model.eval()
    loss_total = torch.zeros((), device=images.device)
    predictions = []
    for batch in indices.split(batch_size):
        logits = model(images[batch])
        loss_total += F.cross_entropy(logits, labels[batch], reduction="sum")
        predictions.append(logits.argmax(1))
    predicted = torch.cat(predictions)
    return loss_total.item() / len(indices), predicted.eq(labels[indices]).float().mean().item(), predicted.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--download", action="store_true", help="本地没有 MNIST 时下载")
    parser.add_argument("--smoke", action="store_true", help="仅用 2048 张训练图检查显存和耗时")
    args = parser.parse_args()
    if args.batch_size < 2 or (not args.smoke and args.output is None):
        parser.error("批大小须至少为 2，正式运行须指定 --output")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mixed = device.type == "cuda"
    train = MNIST(args.data_dir, train=True, download=args.download)
    if train.data.shape != (60_000, 28, 28):
        raise ValueError("训练集规模与官方 MNIST 不符")
    permutation = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))
    valid_ids = permutation[:5000].to(device)
    pilot_ids = permutation[5000:].to(device)
    train_x = preprocess(train.data.to(device)).contiguous(memory_format=torch.channels_last)
    train_y = train.targets.to(device)
    model = make_model(args.seed, device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    device_name = torch.cuda.get_device_name(device) if mixed else "CPU"
    print(f"{device_name} | ResNet-18 可训练参数 {parameter_count:,} | 批大小 {args.batch_size} | AMP {mixed}", flush=True)
    if args.smoke:
        tick = perf_counter()
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda", enabled=mixed)
        loss, acc = train_epoch(model, train_x, train_y, pilot_ids[:2048], opt, scaler, args.batch_size, args.seed + 1)
        memory = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if mixed else 0
        print(f"试跑 2048 张 | {perf_counter()-tick:.2f} 秒 | 损失 {loss:.4f} | 准确率 {acc:.2%} | 峰值已分配显存 {memory:.0f} MiB", flush=True)
        return
    del model

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    candidates = (0.01, 0.03)
    pilot_log = []
    for lr in candidates:
        model = make_model(args.seed, device)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        scaler = torch.amp.GradScaler("cuda", enabled=mixed)
        for epoch in (1, 2):
            tick = perf_counter()
            tr_loss, tr_acc = train_epoch(model, train_x, train_y, pilot_ids, opt, scaler, args.batch_size, args.seed + epoch)
            va_loss, va_acc, _ = evaluate(model, train_x, train_y, valid_ids, args.batch_size)
            row = dict(lr=lr, epoch=epoch, train_loss=tr_loss, train_accuracy=tr_acc,
                       valid_loss=va_loss, valid_accuracy=va_acc, seconds=perf_counter()-tick)
            pilot_log.append(row)
            write_csv(output / "学习率预选.csv", list(row), pilot_log)
            print(f"试训 lr={lr:g} 第 {epoch} 轮 | 验证准确率 {va_acc:.2%} | {row['seconds']:.2f}s", flush=True)
        del opt, model
    ranked = [r for r in pilot_log if r["epoch"] == 2]
    selected_lr = min(ranked, key=lambda r: (-r["valid_accuracy"], r["valid_loss"], r["lr"]))["lr"]
    print(f"选定 lr={selected_lr:g}，重新初始化并训练 20 轮", flush=True)

    model = make_model(args.seed, device)
    opt = torch.optim.SGD(model.parameters(), lr=selected_lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[10, 15], gamma=0.3)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    all_ids = torch.arange(len(train), device=device)
    history = []
    started = datetime.now().astimezone()
    tick = perf_counter()
    for epoch in range(1, 21):
        step_start = perf_counter()
        loss, acc = train_epoch(model, train_x, train_y, all_ids, opt, scaler, args.batch_size, args.seed + epoch)
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], loss=loss, accuracy=acc, seconds=perf_counter()-step_start)
        history.append(row)
        write_csv(output / "训练记录.csv", list(row), history)
        print(f"正式训练 {epoch:02d}/20 | lr={row['lr']:g} | loss={loss:.5f} | acc={acc:.2%} | {row['seconds']:.2f}s", flush=True)
        scheduler.step()
    train_time = perf_counter() - tick
    checkpoint = output / "ResNet18_MNIST.pt"
    torch.save(model.state_dict(), checkpoint)
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    # 选参与训练结束后才读取独立测试集，预测按官方样本原序导出。
    test = MNIST(args.data_dir, train=False, download=args.download)
    if test.data.shape != (10_000, 28, 28):
        raise ValueError("测试集规模与官方 MNIST 不符")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    _, _, predicted = evaluate(model, preprocess(test.data.to(device)), test.targets.to(device),
                               torch.arange(len(test), device=device), args.batch_size)
    truth = test.targets.numpy()
    matrix = np.bincount(truth * 10 + predicted, minlength=100).reshape(10, 10)
    tp = matrix.diagonal()
    correct = int(tp.sum())
    errors = len(truth) - correct
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    f1 = 2 * tp / (support + predicted_count)
    metrics = dict(total=len(truth), correct=correct, errors=errors, accuracy=correct/len(truth),
                   error_rate=errors/len(truth), macro_f1=float(f1.mean()), trainable_parameters=parameter_count,
                   checkpoint_sha256=checkpoint_hash)
    config = dict(seed=args.seed, device=device_name, torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), python=platform.python_version(),
                  cuda=torch.version.cuda, batch_size=args.batch_size, epochs=20, pilot_epochs=2,
                  pilot_train=55000, pilot_valid=5000, final_train=60000, test=10000,
                  lr_candidates=list(candidates), selected_lr=selected_lr, lr_milestones=[10, 15],
                  lr_gamma=0.3, optimizer="SGD", momentum=0.9, weight_decay=0,
                  loss="cross_entropy", augmentation=False, precision="FP16 AMP" if mixed else "FP32",
                  evaluation_precision="FP32", input_shape=[1, 32, 32], weights="None",
                  train_seconds=train_time, started_at=started.isoformat(),
                  peak_allocated_mib=torch.cuda.max_memory_allocated(device)/(1024**2) if mixed else None,
                  checkpoint_sha256=checkpoint_hash,
                  split_sha256=hashlib.sha256(permutation.numpy().astype("<i8").tobytes()).hexdigest())
    (output / "测试指标.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (output / "运行配置.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(output / "测试预测.csv", ["test_index", "true", "predicted", "correct"],
              (dict(test_index=i, true=int(a), predicted=int(b), correct=int(a == b))
               for i, (a, b) in enumerate(zip(truth, predicted))))
    write_csv(output / "混淆矩阵.csv", ["true"] + [str(j) for j in range(10)],
              (dict(true=i, **{str(j): int(matrix[i, j]) for j in range(10)}) for i in range(10)))
    write_csv(output / "按类别统计.csv", ["true", "total", "predicted", "correct", "errors", "f1"],
              (dict(true=i, total=int(support[i]), predicted=int(predicted_count[i]), correct=int(tp[i]),
                    errors=int(support[i] - tp[i]), f1=float(f1[i])) for i in range(10)))
    for filename, figure in (("训练曲线.png", plot_training(history)), ("混淆矩阵.png", plot_confusion(matrix))):
        figure.savefig(output / filename, dpi=180)
        plt.close(figure)
    _, records = export_error_examples(test.data.numpy(), truth, predicted, matrix, output)
    write_csv(output / "错例索引.csv", ["pair", "pair_count", "role", "test_index", "true", "predicted"], records)
    print(f"测试集 {len(truth):,} 张 | 正确 {correct:,} | 错误 {errors} | 准确率 {metrics['accuracy']:.2%} | 宏 F1 {metrics['macro_f1']:.2%}", flush=True)


if __name__ == "__main__":
    main()
