# NPCL

面向生物医学关联预测的超图与元路径邻域–路径互补学习

[English](README.md)

NPCL 通过学习互补的邻域与路径表示预测生物医学关联。以中介为锚点的超图聚合共享结构上下文，元路径实例保留中介、桥接实体与候选目标之间的具体连接。两个视图通过低秩中间状态融合相互结合，选择型与累积型注意力分别建模连接相关性和累积证据，最终用于关联评分。

本仓库提供主任务模型、四个生物医学数据集的预处理输入、各数据集的配置，以及完整的五折训练、验证和测试流程。

![NPCL 方法框架。](assets/methods.png)

*NPCL 方法框架。*

## 方法亮点

- **邻域–路径互补学习。** 相似的邻域背景可能对应不同的候选连接。NPCL 通过超图提取共享邻域上下文，通过元路径保留中介、桥接实体与目标之间的对应关系，兼顾共同背景与候选差异。
- **聚合前的跨视图融合。** NPCL 在元路径评分与聚合前引入邻域状态，再将路径信息沿支持关系反馈至超图目标状态，通过共享低秩映射实现两个视图在表示形成过程中的互补更新。
- **相关性与累积支持联合建模。** 针对归一化注意力容易弱化连接数量信息的问题，NPCL 结合选择型与累积型注意力头，同时保留连接的相对重要性和相关性加权的累积支持强度。

## 快速开始

### 1. 安装环境

使用 Python 3.11。完整实验建议使用支持 CUDA 的 GPU，也支持 CPU 运行。

在仓库根目录执行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

依赖包括 PyTorch 2.6.0、NumPy 和 scikit-learn。使用 GPU 时，请安装与本地 CUDA 环境兼容的 PyTorch 版本。

### 2. 检查运行流程

```bash
python -B -m unittest discover -s tests -v
```

CPU 测试使用合成数据检查图构建、训练、验证集模型选择、测试预测与指标计算，覆盖 NoncoRNA 的轮换监督流程。

### 3. 运行单折训练与测试

```bash
python -m npcl --dataset CTD --fold 1 --device cuda:0
```

该命令按照 [configs/CTD.json](configs/CTD.json) 的设置完成一折训练，再使用验证集选定的模型在测试集上评估。

## 训练与评估

各数据集使用 [configs/](configs) 中的对应配置和 [data/](data) 中的固定划分。主实验流程采用以下设置：

- 五折评估，每折包含独立的训练、验证和测试数据。
- 预测关系的传播图仅使用训练关联。
- 根据验证集 AUROC 选择模型检查点。
- 在验证集上选择 MCC 分类阈值，并在测试前固定。
- 对全部候选目标进行过滤排序，排除当前评估正例之外的其他已知正关联。
- 最多训练 200 个 epoch，至少训练 40 个 epoch 后允许早停，耐心值为 25 次验证检查。

PrimeKG、CTD 和 Open Targets 使用随机种子 42、正负样本平衡的分类划分，以及按源查询组织的小批量训练。NoncoRNA 使用随折编号偏移的随机种子、度匹配负采样和四个轮换监督分区，其支持关系仅由当前用于构图的训练正例构建。

选择任意数据集运行完整五折实验：

```bash
python -m npcl --dataset OpenTargets --device cuda:0
python -m npcl --dataset CTD --device cuda:0
python -m npcl --dataset PrimeKG --device cuda:0
python -m npcl --dataset NoncoRNA --device cuda:0
```

每条命令依次运行对应数据集的五折实验，并汇总测试结果。

| 数据集参数 | 源实体 | 目标实体 | 中介 | 预测关联 |
|:---|:---|:---|:---|:---|
| `OpenTargets` | 药物 | 靶标 | 疾病 | 药物–靶标 |
| `CTD` | 化学物质 | 基因 | 疾病 | 化学物质–基因 |
| `PrimeKG` | 药物 | 靶标 | 疾病 | 药物–靶标 |
| `NoncoRNA` | ncRNA | 药物 | 表型 | ncRNA–药物 |

通过 `--fold 1` 至 `--fold 5` 指定单折，通过 `--device cpu` 使用 CPU，通过 `--data-root` 修改输入目录。如需单独保存新实验：

```bash
python -m npcl --dataset PrimeKG --device cuda:0 --output runs/new_experiment
```

每次运行请使用新的输出目录。隐藏维度、融合秩、dropout 和学习率在对应数据集的配置文件中设置。

## 输出文件

默认情况下，完整实验生成以下文件：

```text
runs/<dataset>/
├── fold1/
│   ├── config.json          # 当前折使用的配置
│   ├── history.jsonl        # 训练损失与验证记录
│   ├── best.pt              # 验证集选定的模型
│   ├── result.json          # 验证/测试指标及 MCC 阈值
│   └── predictions.npz      # 分类 logits 与排序分数
├── fold2/
├── fold3/
├── fold4/
├── fold5/
└── summary.json             # 五折测试均值与标准差
```

JSON 中的指标使用小数形式，终端汇总表使用百分数。排序指标处理并列分数，五折标准差使用 `ddof=0`。

检查点与预测文件在运行时保存，并由 `.gitignore` 排除在版本控制之外。

## 数据

仓库包含可直接使用的实验输入与固定划分：

```text
data/
├── OpenTargets/
├── CTD/
├── PrimeKG/
└── NoncoRNA/
```

每个数据集目录包含：

- `data.npz`：节点属性、节点标识与类型、正关联，以及支持关系或证据记录。
- `fold1.npz`–`fold5.npz`：训练、验证和测试划分。NoncoRNA 还包含轮换监督分区信息。

| 数据集 | 源实体数 | 目标实体数 | 中介数 | 正关联数 |
|:---|---:|---:|---:|---:|
| Open Targets | 1,249 | 537 | 549 | 2,174 |
| CTD | 697 | 620 | 376 | 9,685 |
| PrimeKG | 784 | 406 | 470 | 3,808 |
| NoncoRNA | 523 | 65 | 102 | 1,970 |

表中统计对应预处理后的实验子集。Open Targets 使用 `openTargetsSafe` 输入。NoncoRNA 原始存档中的第 0–4 折对应本仓库中的第 1–5 折。

## 仓库结构

```text
.
├── assets/
│   └── methods.png          # 论文方法主图
├── configs/                 # 各数据集的训练配置
├── data/                    # 预处理输入与固定五折划分
├── npcl/
│   ├── __main__.py          # 实验入口与五折汇总
│   ├── data.py              # 数据加载与折内图构建
│   ├── model.py             # 完整 NPCL 架构
│   ├── engine.py            # 训练、验证选择与测试预测
│   ├── metrics.py           # 分类与过滤排序指标
│   └── protocol.py          # 度匹配负采样
├── tests/
│   └── test_pipeline.py     # 轻量 CPU 回归测试
└── requirements.txt
```

## 引用

**Neighborhood–Path Complementary Learning with Hypergraphs and Metapaths for Biomedical Association Prediction**

Zhihao Ma, Yu Chen, Xidong Xi, and Guitao Cao.
