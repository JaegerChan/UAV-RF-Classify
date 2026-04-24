# DroneRFa 论文复现：ResNet-18 + `.mat` 批量训练

《DroneRFa：用于侦测低空无人机的大规模无人机射频信号数据集》（`DOI: 10.11999/JEIT230570`）**第 4.3 节**描述的 **基于深度学习表征** 方案：**短时傅里叶变换（STFT）→ ResNet-18 多类分类**，训练超参与论文一致或可直接对齐。

## 论文设定（本实现对应关系）

| 项目 | 论文描述 | 本仓库实现 |
| --- | --- | --- |
| 数据格式 | `.mat`，含 `RF0_I/Q`、`RF1_I/Q` | 默认读取 `RF0_I`、`RF0_Q`；可用 `--use-rf1` 切换 |
| 标签来源 | 文件名前缀 `T` + 二进制串 | `label_utils.parse_drone_type_key()` 解析，例如 `T0010_D01_S1110.mat` → `T0010` |
| 单样本长度 | 每 **1,000,000** 采样点为一个样本，样本间 **不重叠** | `--segment-len 1000000`，`enumerate_segments()` 步进切分 |
| 采样率 | 采集 **100 MS/s** | `--sample-rate 100000000` |
| STFT | 窗长 **1024**、滑动重复率 **0.5** | `nperseg=1024`，`hop=512`（`overlap_ratio=0.5`） |
| 网络输入 | **(2, 1024, 1024)** | 通道1：对数幅度谱；通道2：相位谱；若 STFT 网格不为 1024，则 **双线性插值** 到 `1024×1024` |
| 模型 | **ResNet-18** | `torchvision.models.resnet18(weights=None)`，并将 `conv1` 改为 **2 通道** |
| 损失函数 | 交叉熵 | `nn.CrossEntropyLoss()` |
| 优化器 | **Adam**，学习率 **0.001** | 默认 `Adam(lr=1e-3, weight_decay=0)`；可用 `--weight-decay` 加 L2，**与论文baseline对照时建议保持 0** |
| 学习率调度 | 论文未规定 | 可选 `--lr-scheduler`（详见下文「学习率与正则」）；默认 `none` 表示**整个训练过程固定 `--lr`** |
| batch | **32** | `--batch-size 32`（`1024×1024` 显存占用大，8GB 级 GPU 常需改为 **1～8**） |
| 划分比例 | **6∶2∶2** 随机划分训练/验证/测试 | `stratified_split_622()`：优先 `sklearn` **按机型标签分层**；若无法满足分层条件则回退为随机划分 |
| 评价指标 | 论文表 5：macro 的 Acc/P/R/F1 + fps | 测试阶段输出 **macro P/R/F1**、**整体准确率**（`trace(cm)/sum(cm)`），并给出 **近似 fps**（含 DataLoader 开销，**与论文测量口径可能不同**，见下文） |

## 依赖安装

在项目目录执行：

```bash
py -3 -m pip install -r requirements.txt
```

主要依赖：`numpy`、`scipy`、`torch`、`torchvision`、`tqdm`、`h5py`、`scikit-learn`、`matplotlib`（用于训练曲线与混淆矩阵图）。

> **GPU**：强烈推荐 CUDA 版 PyTorch；`1024×1024` 输入显存占用显著高于 `224×224`。训练前会在 GPU 上做一次 **单 batch 探针**（`cuda_probe_one_train_step`），显存不足时会尽早报错并提示减小 `--batch-size`。

## 数据目录与文件名要求

1. 将所有 `.mat` 放在同一根目录（或子目录）下。默认 **递归** 扫描；若只要根目录一层，请加 `--no-recursive`。
2. 未指定 `--data-root` 时，默认扫描与本仓库同级的 **`DroneRFa`** 目录（与 `train_paper.py`、`preprocess_stft_cache.py` 中 `_DEFAULT_DATA_ROOT` 一致）。
3. 文件名必须符合论文命名规则，且能解析出 **`T` 机型字段**（`^T([01]+)_`）。`D`、`S` 字段当前不参与分类标签（仅 `T` 作为类别）。
4. 每个 `.mat` 内应包含 `RF0_I`、`RF0_Q`（或 `--use-rf1` 时的 `RF1_I`、`RF1_Q`）。变量为 **MATLAB v7.3（HDF5）** 时推荐安装 `h5py` 以便按切片读取；老版本 `.mat` 会走 `scipy.io.loadmat`（对大文件可能较慢）。

## 训练方式 A：在线读 `.mat` + STFT

```bash
py -3 train_paper.py --data-root "D:\DroneRFaData" --output-dir outputs_paper
```

## 训练方式 B：离线 STFT 缓存（推荐大库）

**步骤 1**：预处理写出每张谱图的 `.pt` 与清单（与训练参数一致，尤其是 `--segment-len`、`--sample-rate`、`--stft-window`、`--use-rf1`）：

```bash
py -3 preprocess_stft_cache.py --data-root "D:\DroneRFaData" --output-dir "D:\DroneRFaData\stft_cache"
```

生成目录包含：`cache_config.json`、`manifest.jsonl`、`tensors/*.pt`。

**步骤 2**：训练时指向缓存根目录（不再读 `.mat`、不做 STFT）：

```bash
py -3 train_paper.py --spectrogram-cache "D:\DroneRFaData\stft_cache" --output-dir outputs_paper
```

缓存与当前训练的 `segment_len`、`sample_rate`、`use_rf1`、`stft_window` 必须一致，否则脚本会报错退出。

## 常用训练参数

- `--segment-len 1000000`、`--sample-rate 100000000`：论文默认。
- `--batch-size`、`--lr 1e-3`：与论文一致时 batch 为 32；显存紧张请减小 batch。
- `--use-amp`：CUDA 上启用自动混合精度，通常更快、更省显存。
- `--no-pin-memory`：若遇偶发 CUDA/驱动问题可尝试关闭 DataLoader 的 `pin_memory`。
- `--epochs 200 --patience 30`：论文写“训练至损失不再下降”；此处用 **验证集准确率 + patience** 作为可复现的工程近似。
- `--stft-window hann`：STFT 窗（论文 4.3 未重复窗函数类型；4.1 可视化示例用汉明窗，可尝试 `--stft-window hamming`）。
- `--num-workers 0`：Windows 默认 `0` 更稳；Linux 可增大以提速。
- `--device auto|cuda|cpu`：默认 `auto`。

### 学习率与正则（可选，用于工程实验）

默认与论文常规定点训练一致：**无权重衰减**（`--weight-decay 0`）、**无学习率调度**（`--lr-scheduler none`）。下列参数均写入 `run_meta.json`；检查点中可保存 `scheduler` 的 `state_dict`（无调度时为 `null`）。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--weight-decay` | `0` | Adam 的 L2 系数；可试 `1e-4`～`1e-2` 缓解过拟合，**与论文逐表对比时建议 0** |
| `--lr-scheduler` | `none` | `none`：固定 `--lr`；`step` / `multistep` / `cosine` / `plateau`：在 epoch 末更新学习率（`plateau` 按**验证集准确率**是否停滞触发） |
| `--lr-step-size` | `30` | `step`：每经过该 epoch 数，lr 乘 `--lr-gamma` |
| `--lr-gamma` | `0.1` | `step` / `multistep` 的乘性衰减因子 |
| `--lr-milestones` | `100,150` | `multistep`：逗号分隔的 epoch，到达后 lr 乘 `--lr-gamma` |
| `--lr-cosine-t-max` | `0` | `cosine` 的 `T_max`；**0 表示取 `--epochs`** |
| `--lr-min` | `0` | `cosine` 的 `eta_min`；`plateau` 的 `min_lr` 下界 |
| `--lr-plateau-factor` | `0.5` | `plateau`：触发时 lr 乘该因子 |
| `--lr-plateau-patience` | `5` | `plateau`：验证集准确率连续多少个 epoch 未提升则降 lr（**与早停 `--patience` 含义不同**） |

**示例**（在谱图缓存与 AMP 已开启的前提下试 L2 + 按验证集降 lr）：

```bash
py -3 train_paper.py --spectrogram-cache "D:\DroneRFaData\stft_cache" --output-dir outputs_paper --use-amp --num-workers 4 ^
  --weight-decay 1e-4 ^
  --lr-scheduler plateau --lr-plateau-patience 8 --lr-plateau-factor 0.5 --lr-min 1e-6
```

（Linux 下将行末 `^` 换为 `\` 并写成一行即可。）

## 仅评估（加载已训练权重）

```bash
py -3 train_paper.py --data-root "D:\DroneRFaData" --eval-only --checkpoint outputs_paper/best_resnet18_paper.pth --output-dir outputs_paper_eval
```

使用缓存数据评估时，将 `--data-root` 换为 `--spectrogram-cache <缓存目录>`，与训练时划分一致（相同 `--seed` 与数据清单）。

## 输出文件（`--output-dir`）

| 文件 | 说明 |
| --- | --- |
| `best_resnet18_paper.pth` | 验证集准确率最优时的权重（含 `optimizer`、**`scheduler`**（可选）、`epoch`、`best_val_acc`、`label_map`、`args` 等） |
| `run_meta.json` | 样本数、划分信息、标签表、是否使用谱图缓存、**`weight_decay` 与 lr 调度相关参数**等元数据 |
| `training_history.json` | 每个 epoch 的 `train_loss`、`val_acc` 与**当前 `lr` 序列**（训练正常结束后写入） |
| `training_curves.png` | **训练损失** 与 **验证准确率** 随 epoch 变化曲线（双子图） |
| `confusion_test.npy` | 测试集混淆矩阵 `cm[true, pred]`，整型计数 |
| `confusion_matrix_test.png` | 与论文图类似的 **可视化混淆矩阵**：主区为计数（对角深蓝底白字），右侧为按行的 **召回率 / 错分率**，下方为按列的 **精确率 / 错分率** |
| `test_metrics.json` | 测试集整体准确率、macro P/R/F1、近似 fps |

`--eval-only` 时仍会写出 `confusion_test.npy` 与 `confusion_matrix_test.png`（无训练则无 `training_*` 曲线文件）。

## 辅助脚本

- **`count_mat_segments.py`**：不跑 STFT，仅按 `enumerate_segments` 规则统计每文件段数、总段数、按 `T` 标签聚合，并可预览 `6:2:2` 划分条数。

```bash
py -3 count_mat_segments.py --data-root "D:\DroneRFaData"
```

## 与论文可能存在的实现差异（建议知晓）

1. **STFT 绝对网格**：论文给出输入张量 **(2,1024,1024)**。真实 STFT 的频率维通常为 `nfft//2+1`（例如 513），时间维随样本长度变化；本实现用 **双线性插值** 对齐到 `1024×1024`，属于工程对齐方式，论文未给出插值细节。
2. **窗函数**：4.3 节只明确窗长与重叠率；默认 `hann` 与 `scipy.signal.stft` 一致，若你要严格贴近 4.1 的汉明窗可视化设定，可改用 `hamming` 做实验对照。
3. **训练停止准则**：论文描述为“损失不再下降”；本脚本使用 **验证集准确率 + patience** 作为停止条件，便于自动复现。
4. **fps**：论文表 5 的 fps 与硬件/是否包含数据解码与预处理强相关；本仓库 `approx_fps` **仅作粗测参考**，不保证与论文同机同口径一致。
5. **RF0 vs RF1**：论文采集为双通道监测；深度实验小节未强制指定使用哪路 IQ。默认 **RF0**；你可切换 `--use-rf1` 做对照实验。
6. **离线缓存 STFT 设备**：`preprocess_stft_cache.py` 可选 `--stft-device cuda`（`torch.stft`）；与 CPU 上 SciPy STFT **非逐元素完全一致**，训练与预处理应固定一种流水线以免分布漂移。
7. **权重衰减与 lr 调度**：论文表仅给出 **点学习率 0.001** 与 Adam。本脚本可选 `--weight-decay` 与 `--lr-scheduler`；**与原文数值严格对照时**请使用 `weight_decay=0` 且 `lr_scheduler=none`（默认即如此）。

## 仓库文件说明

| 文件 | 作用 |
| --- | --- |
| `label_utils.py` | `.mat` 文件名解析与标签表构建 |
| `mat_iq_loader.py` | 读取 IQ 长度与切片（兼容 HDF5 / 老 `.mat`） |
| `paper_stft.py` | 论文 STFT 参数与 `(2,1024,1024)` 张量构造 |
| `paper_resnet.py` | 2 通道输入的 ResNet-18 |
| `paper_dataset.py` | 样本索引、`Dataset`、`6:2:2` 划分、谱图缓存读取 |
| `paper_plotting.py` | 训练曲线与论文风格混淆矩阵图保存 |
| `preprocess_stft_cache.py` | `.mat` → 离线 `.pt` 谱图缓存 |
| `train_paper.py` | 训练 / 验证 / 测试、指标与图表输出 |
| `count_mat_segments.py` | 仅统计可切分段数与划分预览 |

## 最小自检（无全量数据时）

任选少量 `.mat`，保证每类至少能切出 **2** 个以上样本（否则 `sklearn` 分层划分会失败并回退随机划分）。若只有极少文件，请先确认 **文件名 `T` 字段** 与 **IQ 变量名** 是否与论文一致。

## 图表与中文字体

混淆矩阵与训练曲线图在 Windows 上优先使用 **微软雅黑 / 黑体**。若在 Linux 等环境中文乱码，请在 `paper_plotting.py` 的 `_setup_chinese_font()` 中把 `font.sans-serif` 首项改为你系统已安装的中文无衬线字体。
