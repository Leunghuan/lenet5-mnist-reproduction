# LeNet-5 手写数字识别与 ResNet-18 对照

使用 PyTorch 在 MNIST 上复现 LeCun 等人 1998 年的 LeNet-5 基础实验。模型保留论文的可学习下采样、C3 部分连接和固定 RBF 数字模板。实验采用小批量 SGD、动量和分段学习率，测试前从训练集另划 5,000 张图选择学习率。

课程报告所用的 RTX 4050 实验在 10,000 张官方测试图中正确识别 9,886 张，错分 114 张，准确率 **98.86%**。正式训练从随机初始化开始。训练结果会随运行环境和设备变化。

![MNIST 测试集混淆矩阵，行是真实数字，列是预测数字](results/混淆矩阵.png)

## 从头运行

在 Windows PowerShell 中进入本仓库根目录。已记录的运行环境为 Python 3.13.14、PyTorch 2.9.1+cu128、torchvision 0.24.1+cu128 和 NVIDIA GeForce RTX 4050 Laptop GPU。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

需要用 CPU 时，将上面的 PyTorch 安装命令换成下方这一条。Notebook 根据可用设备自动选择 CUDA 或 CPU。报告指标来自 CUDA 运行。 [PyTorch 官方版本安装说明](https://pytorch.org/get-started/previous-versions/)

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
```

在同一个 PowerShell 窗口启动 JupyterLab。

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

打开 `LeNet5_MNIST复现.ipynb`，选择当前虚拟环境的 `Python 3 (ipykernel)` 内核，依次运行全部单元格。安装完成后也可以用下方命令一次执行整个 Notebook。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 --ExecutePreprocessor.kernel_name=python3 --output "LeNet5_MNIST执行记录.ipynb" "LeNet5_MNIST复现.ipynb"
```

首次运行时，torchvision 下载并校验 MNIST。完成后到 `运行结果/<本次时间戳>/` 查看训练记录、学习率预选、模型权重、10,000 行测试预测、测试指标、混淆矩阵和错例图。每次完整运行保存到新的目录。 [torchvision MNIST 文档](https://docs.pytorch.org/vision/0.24/generated/torchvision.datasets.MNIST.html)

下载中断时，可以将已有的四个官方压缩文件放入仓库下的 `data/MNIST/raw/`，再重新运行 Notebook。文件名为 `train-images-idx3-ubyte.gz`、`train-labels-idx1-ubyte.gz`、`t10k-images-idx3-ubyte.gz` 和 `t10k-labels-idx1-ubyte.gz`。torchvision 会校验并解压这些文件。

## 本地复跑核验

2026 年 12 月 3 日在新目录中用 nbconvert 执行，沿用已有的 Python 环境。在线下载停滞后，复跑从四个经 torchvision MD5 校验的 MNIST 压缩文件开始，重新解压并从头训练。14 个代码单元执行完成，正式训练 20 轮耗时 63.17 秒。测试正确 9,886 张，错分 114 张，与课程报告一致。逐条测试预测与混淆矩阵、错例索引交叉核对通过。 [复跑核验记录](results/复跑核验.json)

## 文件与结果

| 文件或目录 | 内容 |
| --- | --- |
| `LeNet5_MNIST复现.ipynb` | 下载数据、检查网络、试训选参、正式训练 20 轮、测试与导图 |
| `lenet5.py` | 像素预处理、LeNet-5 网络和含背景能量的判别损失 |
| `experiment.py` | 训练、评估、混淆矩阵与错例导出 |
| `results/` | 课程报告所用的配置、指标、表格和图片，以及本地复跑核验记录 |

混淆矩阵的行是真实数字，列是预测数字。课程报告所用运行中，真实数字 9 被预测为 4 共 8 次，真实数字 5 被预测为 3 共 7 次。错例图按测试索引选取样本，每行配有一个同类正确样本，可用 [错例索引](results/错例索引.csv) 回查。

![三组常见错分方向的原图与正确样本](results/错例与同类正确样本.png)

## 来源与实现差异

- 原论文提供了 LeNet-5 的网络结构、C3 连接表、固定数字模板和判别损失。论文用随机对角 Levenberg–Marquardt 方法更新，本实验采用 PyTorch SGD。 [Gradient-Based Learning Applied to Document Recognition](https://leon.bottou.org/papers/lecun-98h)
- 第三方实现用于对照阅读。本仓库根据原文恢复了 C3 的 60 对部分连接、S2 和 S4 中可学习的系数与偏置，并保留判别损失里的背景能量项。 [LeNet_5-from-scratch](https://github.com/pop123-ux/LeNet_5-from-scratch)

## ResNet-18 对照实验

从 torchvision 的 `resnet18(weights=None, num_classes=10)` 开始。将首层替换为 3×3 单通道、步幅 2 的卷积，移除初始最大池化，保留四组残差块和全局平均池化。输入沿用 LeNet-5 的 32×32 补边及灰度映射。 [ResNet 论文](https://arxiv.org/abs/1512.03385) · [torchvision 实现](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html)

两组使用相同的 MNIST 官方划分、随机种子 42、55,000/5,000 试训划分、批大小 64、SGD 动量 0.9 和正式训练 20 轮。ResNet-18 使用交叉熵，候选学习率 0.01 和 0.03，各试训两轮后按验证准确率选参。CUDA 环境用 FP16 AMP 训练并用 FP32 测试。原有 LeNet-5 记录来自 FP32 训练。

### 重新训练

在本目录使用上文的同一 Python 环境。下例的 `--download` 允许 torchvision 在缺少 MNIST 文件时下载。已有数据时可指定包含 `MNIST/raw` 的目录。

```powershell
.\.venv\Scripts\python.exe resnet18_compare.py --data-dir data --download --output "运行结果\ResNet18"
```

运行目录须使用新名称。试跑可在同一条命令里使用 `--smoke`，用 2,048 张训练图检查显存和耗时。试跑指标只用于检查运行。正式脚本在完成选参与训练后才读取 10,000 张官方测试图，并输出权重、日志、逐图测试预测和图表。

### 复算配对结果

使用仓库中保存的两份预测直接复算，或将 ResNet-18 的预测路径换成本次训练输出。

```powershell
.\.venv\Scripts\python.exe summarize_comparison.py --lenet-predictions "results\对照实验\LeNet5测试预测.csv" --resnet-predictions "results\对照实验\ResNet18测试预测.csv" --output "运行结果\配对结果"
```

使用同一测试样本的索引和真实标签对齐两份预测。`results/对照实验` 包含本次运行配置、正式训练记录、两份预测表和配对汇总。宏平均 F1 对 10 个类别等权平均。配对汇总记录两者均正确、仅一方正确和两者均错分的计数。

本次 RTX 4050 对照的正式训练耗时 420.7 秒。ResNet-18 测试准确率 99.46%，错分 54 张，宏 F1 为 99.45%。LeNet-5 测试准确率为 98.86%，错分 114 张。两份预测按测试索引和标签逐项核对。 [对照汇总](results/对照实验/对照汇总.json)

可回查同类配对错例，MNIST 官方测试集的零起始索引为 740、115、2130。输入图的真实标签均为 4，可在两份预测表中按索引回查。
