"""
train_paper.py
==============

按论文第 4.3 节配置训练 ResNet-18 无人机机型分类模型。

主要流程
--------
1.  - 方式 A:扫描 .mat 并在线 STFT; 
    - 方式 B: --spectrogram-cache 指向 preprocess_stft_cache.py 的输出, 只读缓存张量;
2. 用文件名解析 "T..." 标签并建立类别表(缓存模式则从 cache_config.json 读取已建立的表)
3. 将每个文件按 segment_len(默认 1,000,000) 无重叠切片(缓存模式切片已在预处理阶段完成)
4. 6:2:2 划分训练/验证/测试, Adam + CrossEntropyLoss; 默认论文一致: lr=1e-3, weight_decay=0, 无内置 lr 调度
5. 以验证集准确率保存最优模型
6. 测试集上统计整体准确率、macro P/R/F1 与近似 fps
7. 在 --output-dir 写入:
   - training_curves.png(损失与验证准确率随 epoch)
   - training_history.json
   - confusion_matrix_test.png(带召回/精确率边注的混淆矩阵), 并保留 confusion_test.npy

早停（工程近似）
----------------
论文文字为“训练至网络损失不再下降”。本脚本使用 验证集准确率 + patience 早停
原因:loss平台期与 val_acc平台期在深度网络训练中不完全等价,用 val_acc更贴近论文“保存最高平均识别准确度模型”的描述,且易于自动复现。

指标说明
--------
- overall_accuracy:trace(混淆矩阵) / 总样本数,即常见 整体正确率。
- macro_Precision/Recall/F1:先按类计算 Precision/Recall/F1, 再对各类算术平均。
- approx_fps:包含 DataLoader 取 batch 的时间，不等价于纯模型推理吞吐，与论文表 5 的 fps 可能口径不同，仅作工程对比。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.optim import Adam
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    MultiStepLR,
    ReduceLROnPlateau,
    StepLR,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from label_utils import build_label_mapping, collect_mat_files
from paper_dataset import (
    CachedSpectrogramDataset,
    DroneRFaPaperMatDataset,
    enumerate_segments,
    load_spectrogram_cache_bundle,
    stratified_split_622,
)
from paper_plotting import (
    ordered_class_names,
    save_confusion_matrix_paper_style,
    save_training_curves,
)
from paper_resnet import build_resnet18

# 与仓库同级的 DroneRFa 目录：放置全部 .mat 时可直接运行而省略 --data-root。
_DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "DroneRFa"


def _validate_cache_against_args(
    cfg: Dict[str, object], args: argparse.Namespace
) -> None:
    """保证训练参数与预处理 cache_config.json 一致，避免误用不匹配的缓存。"""
    if int(cfg["segment_len"]) != int(args.segment_len):
        raise RuntimeError(
            f"缓存 segment_len={cfg['segment_len']} 与当前 --segment-len={args.segment_len} 不一致。"
        )
    if abs(float(cfg["sample_rate"]) - float(args.sample_rate)) > max(
        1.0, abs(args.sample_rate) * 1e-7
    ):
        raise RuntimeError(
            f"缓存 sample_rate={cfg['sample_rate']} 与当前 --sample-rate={args.sample_rate} 不一致。"
        )
    if bool(cfg.get("use_rf1", False)) != bool(args.use_rf1):
        raise RuntimeError("缓存 use_rf1 与当前 --use-rf1 不一致。")
    if str(cfg.get("stft_window", "")) != str(args.stft_window):
        raise RuntimeError(
            f"缓存 stft_window={cfg.get('stft_window')!r} 与当前 --stft-window={args.stft_window!r} 不一致。"
        )


def resolve_device(name: str) -> torch.device:
    """有 CUDA 则用 GPU"""
    n = name.strip().lower()
    if n == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if n == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "指定了 --device cuda, 但 torch.cuda.is_available() 为 False。"
            )
        return torch.device("cuda")
    if n == "cpu":
        return torch.device("cpu")
    raise ValueError(f"未知 device: {name!r}")


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, args: argparse.Namespace
) -> Optional[Any]:
    """
    由 --lr-scheduler 创建学习率调度器。

    - none: 与论文常规定点学习率一致(不在 epoch 间改 lr)
    - plateau: 按**验证集准确率**是否平台期降 lr(mode=max)
    - 其他: 在 epoch 末 step。
    """
    name = str(args.lr_scheduler).strip().lower()
    if name in ("", "none"):
        return None
    if name == "step":
        return StepLR(
            optimizer, step_size=int(args.lr_step_size), gamma=float(args.lr_gamma)
        )
    if name == "multistep":
        parts = [p.strip() for p in str(args.lr_milestones).split(",")]
        miles = [int(p) for p in parts if p]
        if not miles:
            raise ValueError("--lr-milestones 不能为空(例如 100,150)")
        return MultiStepLR(optimizer, milestones=miles, gamma=float(args.lr_gamma))
    if name == "cosine":
        tmax = (
            int(args.lr_cosine_t_max)
            if int(args.lr_cosine_t_max) > 0
            else int(args.epochs)
        )
        return CosineAnnealingLR(optimizer, T_max=tmax, eta_min=float(args.lr_min))
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(args.lr_plateau_factor),
            patience=int(args.lr_plateau_patience),
            min_lr=float(args.lr_min),
        )
    raise ValueError(f"未知 --lr-scheduler: {name!r}")


def scheduler_step_after_epoch(scheduler: Any, val_acc: float) -> None:
    """在 val 之后、下一 epoch 之前更新 lr。ReduceLROnPlateau 以 val_acc 为指标。"""
    if isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(val_acc)
    else:
        scheduler.step()


def cuda_probe_one_train_step(
    model: nn.Module,
    criterion: nn.Module,
    optimizer,
    train_ds,
    device: torch.device,
    batch_size: int,
    *,
    use_amp: bool,
    scaler: Optional[GradScaler],
) -> None:
    """
    在正式 epoch 前用**当前 batch_size** 做一次前向+反向+step, 尽早暴露 OOM。

    说明: 1024×1024 ResNet-18 激活体积极大, batch_size=32 在 8GB 级显卡上常会 OOM;
    若不在此探针, 部分环境下异步 CUDA 错误会在 Tensor 析构时以 c10_cuda_check 硬崩溃形式出现。
    """
    if device.type != "cuda":
        return
    torch.cuda.empty_cache()
    bs = min(int(batch_size), len(train_ds))
    xb = torch.stack([train_ds[i][0] for i in range(bs)], dim=0).to(device)
    yb = torch.tensor(
        [int(train_ds[i][1]) for i in range(bs)], dtype=torch.long, device=device
    )
    model.train()
    try:
        optimizer.zero_grad(set_to_none=True)
        amp_on = use_amp and scaler is not None
        with torch.amp.autocast("cuda", enabled=amp_on):
            loss = criterion(model(xb), yb)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    except RuntimeError as e:
        low = str(e).lower()
        if "out of memory" in low or "cuda" in low:
            raise RuntimeError(
                "GPU 训练探针失败(多为显存不足 OOM)。1024×1024 的 ResNet-18 占用显存极大, "
                "请先减小 --batch-size(例如 1、2、4), 或改用 --device cpu; "
                "也可设置环境变量 CUDA_LAUNCH_BLOCKING=1 便于定位。\n"
                f"原始异常: {e}"
            ) from e
        raise
    finally:
        torch.cuda.empty_cache()


def set_seed(seed: int) -> None:
    """固定随机种子，保证 ``pytorch / numpy / python random`` 行为可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool = False,
) -> float:
    """
    在给定 loader 上计算 **Top-1 准确率**（整体）。

    说明
    ----
    model 处于 eval 模式，且使用 torch.no_grad()，避免验证阶段构建计算图占用显存。
    """
    model.eval()
    correct = 0
    total = 0
    amp_on = device.type == "cuda" and use_amp
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Val", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp_on):
                logits = model(x)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    *,
    use_amp: bool = False,
    scaler: Optional[GradScaler] = None,
) -> float:
    """
    训练一个 epoch, 返回 平均 batch loss(对 batch 数算术平均, 而非对样本加权)。

    non_blocking=True: 当 pin_memory=True 时, 主机到设备拷贝可与计算重叠(微弱加速)。

    use_amp + scaler: 在 CUDA 上启用 **自动混合精度**, 通常加快卷积并节省显存。
    """
    model.train()
    loss_sum = 0.0
    steps = 0
    amp_on = device.type == "cuda" and use_amp and scaler is not None
    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_on):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        loss_sum += float(loss.item())
        steps += 1
    return loss_sum / max(steps, 1)


def macro_prf1_from_confusion(cm: np.ndarray) -> Tuple[float, float, float, float]:
    """
    由 (C, C) 混淆矩阵 cm[true, pred] 计算评价指标。

    返回
    ----
    (acc, macro_p, macro_r, macro_f1)
        - acc: **整体准确率** sum(diag(cm)) / sum(cm)
        - macro_p/r/f1: 对每一类先按 One-vs-Rest 计算 P/R/F1, 再对类别维求平均。

    公式备注
    --------
    对类 c: 
    TP = cm[c,c]
    FP = sum(cm[:,c]) - TP
    FN = sum(cm[c,:]) - TP
    """
    num_c = cm.shape[0]
    total = float(cm.sum())
    acc = float(np.trace(cm)) / max(total, 1.0)

    precisions = []
    recalls = []
    f1s = []
    for c in range(num_c):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        p = tp / max(tp + fp, 1e-12)
        r = tp / max(tp + fn, 1e-12)
        f1 = 2 * p * r / max(p + r, 1e-12)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
    return acc, float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


@torch.no_grad()
def confusion_and_macro(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    *,
    use_amp: bool = False,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """
    遍历 loader, 统计混淆矩阵并调用 macro_prf1_from_confusion。

    注意
    ----
    该实现是 Python 双层循环 累加 cm, 在 num_classes 很大时仍可接受;
    若类别数上千且 batch 很大, 可改为向量化 bincount 优化(此处保持可读性优先)。
    """
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    amp_on = device.type == "cuda" and use_amp
    for x, y in tqdm(loader, desc="Test", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_on):
            logits = model(x)
        pred = logits.argmax(dim=1)
        for t, p in zip(y.view(-1), pred.view(-1)):
            cm[int(t.item()), int(p.item())] += 1
    metrics = macro_prf1_from_confusion(cm)
    return cm, metrics


@torch.no_grad()
def measure_fps(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup: int = 2,
    *,
    use_amp: bool = False,
) -> float:
    """
    粗略估计 每秒可处理样本数(fps)。

    测量方法
    --------
    1. 先 warmup 个 batch: 触发 CUDA kernel 缓存、cuDNN 算法选择等 一次性开销;
    2. torch.cuda.synchronize() 后, 对整个 loader 做一遍 forward;
    3. fps = 总样本数 / 总耗时。

    限制
    ----
    - 包含 DataLoader 取数、主机到设备拷贝; 不是纯 model.forward 的理论吞吐。
    - 与论文表 5 使用的硬件、是否固定 batch、是否包含 STFT 等可能不同，因此结果 仅作相对参考。
    """
    model.eval()
    amp_on = device.type == "cuda" and use_amp
    it = iter(loader)
    for _ in range(min(warmup, len(loader))):
        x, _ = next(it)
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_on):
            model(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    n = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp_on):
            model(x)
        n += int(x.size(0))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-9)
    return float(n / dt)


def main() -> None:
    """解析命令行参数并组织训练 / 评估流程"""
    parser = argparse.ArgumentParser(
        description="DroneRFa 论文 4.3: ResNet-18; 在线 .mat 或 --spectrogram-cache 离线谱图"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(_DEFAULT_DATA_ROOT),
        help=f"包含 .mat 的根目录(默认：{_DEFAULT_DATA_ROOT}; 递归扫描)",
    )
    parser.add_argument(
        "--no-recursive", action="store_true", help="仅扫描根目录，不递归子文件夹"
    )
    parser.add_argument(
        "--segment-len", type=int, default=1_000_000, help="论文: 每样本 1,000,000 点"
    )
    parser.add_argument(
        "--sample-rate", type=float, default=100e6, help="论文采集: 100 MS/s"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="论文: batch=32; 1024×1024 输入显存极大, 8GB 级 GPU 通常需改为 1~4",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="论文: Adam lr=0.001")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Adam 的 L2 权重衰减；默认 0 与论文基线（无额外正则）一致，可试 1e-4~1e-2",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="none",
        choices=("none", "step", "multistep", "cosine", "plateau"),
        help="学习率策略; none=固定 lr(与论文常规定点训练一致)",
    )
    parser.add_argument(
        "--lr-step-size",
        type=int,
        default=30,
        help="StepLR: 每隔多少 epoch 将 lr 乘 --lr-gamma",
    )
    parser.add_argument(
        "--lr-gamma",
        type=float,
        default=0.1,
        help="StepLR / MultiStepLR 的乘性衰减因子",
    )
    parser.add_argument(
        "--lr-milestones",
        type=str,
        default="100,150",
        help="MultiStepLR: 逗号分隔的 epoch 列表，到达该 epoch 后 lr *= --lr-gamma",
    )
    parser.add_argument(
        "--lr-cosine-t-max",
        type=int,
        default=0,
        help="CosineAnnealingLR 的 T_max; 0 表示用 --epochs",
    )
    parser.add_argument(
        "--lr-min",
        type=float,
        default=0.0,
        help="Cosine/Plateau 的 eta_min 或 min_lr 下界",
    )
    parser.add_argument(
        "--lr-plateau-factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau: 触发时 lr 乘该因子",
    )
    parser.add_argument(
        "--lr-plateau-patience",
        type=int,
        default=5,
        help="ReduceLROnPlateau: val_acc 无提升多少 epoch 后降 lr(与早停 --patience 不同)",
    )
    parser.add_argument(
        "--epochs", type=int, default=200, help="最大训练轮数(论文: 损失不降为止)"
    )
    parser.add_argument(
        "--patience", type=int, default=30, help="验证集准确率 early-stop 容忍轮数"
    )
    parser.add_argument(
        "--num-workers", type=int, default=0, help="Windows 建议 0; Linux 可增大"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="auto: 有 CUDA 用 GPU; cuda/cpu: 强制指定",
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="关闭 DataLoader 的 pin_memory(偶发 CUDA/驱动问题时可试)",
    )
    parser.add_argument(
        "--use-amp",
        action="store_true",
        help="CUDA 上启用自动混合精度 (AMP), 通常加快 ResNet 并省显存; 数据预处理仍在 CPU",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-rf1", action="store_true", help="使用 RF1_I/Q(默认 RF0)"
    )
    parser.add_argument(
        "--stft-window",
        type=str,
        default="hann",
        help="STFT 窗类型(论文 4.3 未重复指定窗函数; 4.1 可视化用汉明窗, 可改为 hamming)",
    )
    parser.add_argument("--output-dir", type=str, default="outputs_paper")
    parser.add_argument(
        "--spectrogram-cache",
        type=str,
        default="",
        help="STFT 离线缓存目录(preprocess_stft_cache.py 的 --output-dir); 设置后训练不再读 .mat",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"device={device} | torch={torch.__version__}")

    cache_path: Optional[Path] = (
        Path(args.spectrogram_cache).resolve()
        if str(args.spectrogram_cache).strip()
        else None
    )
    cfg_cache: Optional[Dict[str, object]] = None
    num_mat_files = 0

    if cache_path is not None:
        refs, cfg_cache, str2id, id2str = load_spectrogram_cache_bundle(cache_path)
        _validate_cache_against_args(cfg_cache, args)
        if not refs:
            raise RuntimeError(f"缓存清单为空: {cache_path}")
        train_seg, val_seg, test_seg = stratified_split_622(refs, seed=args.seed)
        num_mat_files = int(cfg_cache.get("num_mat_files", 0))
        train_ds = CachedSpectrogramDataset(train_seg, cache_path)
        val_ds = CachedSpectrogramDataset(val_seg, cache_path)
        test_ds = CachedSpectrogramDataset(test_seg, cache_path)
        segments = refs
        files = []
    else:
        root = Path(args.data_root)
        files = collect_mat_files(root, recursive=not args.no_recursive)
        if not files:
            raise RuntimeError(f"未找到 .mat 文件: {root}")

        str2id, id2str = build_label_mapping(files)
        segments = enumerate_segments(
            files, str2id, args.segment_len, use_rf1=args.use_rf1
        )
        if not segments:
            raise RuntimeError(
                "没有可用样本：请检查 .mat 是否包含 RF0_I/RF0_Q 且长度>=segment_len"
            )

        train_seg, val_seg, test_seg = stratified_split_622(segments, seed=args.seed)

        train_ds = DroneRFaPaperMatDataset(
            train_seg,
            sample_rate=args.sample_rate,
            segment_len=args.segment_len,
            use_rf1=args.use_rf1,
            stft_window=args.stft_window,
        )
        val_ds = DroneRFaPaperMatDataset(
            val_seg,
            sample_rate=args.sample_rate,
            segment_len=args.segment_len,
            use_rf1=args.use_rf1,
            stft_window=args.stft_window,
        )
        test_ds = DroneRFaPaperMatDataset(
            test_seg,
            sample_rate=args.sample_rate,
            segment_len=args.segment_len,
            use_rf1=args.use_rf1,
            stft_window=args.stft_window,
        )
        num_mat_files = len(files)

    pin = device.type == "cuda" and not args.no_pin_memory
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    num_classes = len(str2id)
    model = build_resnet18(num_classes=num_classes, in_channels=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(), lr=args.lr, weight_decay=float(args.weight_decay)
    )
    scheduler = build_lr_scheduler(optimizer, args)
    amp_on = device.type == "cuda" and args.use_amp
    scaler: Optional[GradScaler] = GradScaler("cuda") if amp_on else None

    if not args.eval_only and device.type == "cuda":
        cuda_probe_one_train_step(
            model,
            criterion,
            optimizer,
            train_ds,
            device,
            args.batch_size,
            use_amp=args.use_amp,
            scaler=scaler,
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "num_files": num_mat_files,
        "num_segments_total": len(segments),
        "num_train": len(train_seg),
        "num_val": len(val_seg),
        "num_test": len(test_seg),
        "labels": id2str,
        "segment_len": args.segment_len,
        "sample_rate": args.sample_rate,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": float(args.weight_decay),
        "lr_scheduler": str(args.lr_scheduler),
        "lr_step_size": int(args.lr_step_size),
        "lr_gamma": float(args.lr_gamma),
        "lr_milestones": str(args.lr_milestones),
        "lr_cosine_t_max": int(args.lr_cosine_t_max),
        "lr_min": float(args.lr_min),
        "lr_plateau_factor": float(args.lr_plateau_factor),
        "lr_plateau_patience": int(args.lr_plateau_patience),
        "optimizer": "Adam",
        "split": "6:2:2 stratified by T-label",
        "spectrogram_cache": str(cache_path) if cache_path is not None else "",
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ckpt_path = out_dir / "best_resnet18_paper.pth"

    if args.eval_only:
        if not args.checkpoint:
            raise RuntimeError("--eval-only 需要 --checkpoint")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        cm, (acc, p, r, f1) = confusion_and_macro(
            model, test_loader, device, num_classes=num_classes, use_amp=args.use_amp
        )
        fps = measure_fps(model, test_loader, device, use_amp=args.use_amp)
        print(
            f"Test Acc={acc:.4f} macroP={p:.4f} macroR={r:.4f} "
            f"macroF1={f1:.4f} approx_fps={fps:.1f}"
        )
        np.save(out_dir / "confusion_test.npy", cm)
        names = ordered_class_names(id2str)
        save_confusion_matrix_paper_style(
            cm, names, out_dir / "confusion_matrix_test.png"
        )
        return

    best_val = -1.0
    best_epoch = -1
    patience_left = int(args.patience)
    hist_epochs: List[int] = []
    hist_train_loss: List[float] = []
    hist_val_acc: List[float] = []
    hist_lr: List[float] = []

    for epoch in range(1, args.epochs + 1):
        lr_ep = float(optimizer.param_groups[0]["lr"])
        tr_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_amp=args.use_amp,
            scaler=scaler,
        )
        val_acc = evaluate(model, val_loader, device, use_amp=args.use_amp)
        hist_epochs.append(epoch)
        hist_train_loss.append(tr_loss)
        hist_val_acc.append(val_acc)
        hist_lr.append(lr_ep)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train_loss={tr_loss:.4f} | "
            f"val_acc={val_acc:.4f} | lr={lr_ep:.2e}"
        )
        if scheduler is not None:
            scheduler_step_after_epoch(scheduler, val_acc)

        if val_acc > best_val + 1e-6:
            best_val = val_acc
            best_epoch = epoch
            patience_left = int(args.patience)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": (
                        scheduler.state_dict() if scheduler is not None else None
                    ),
                    "epoch": epoch,
                    "best_val_acc": best_val,
                    "label_map": id2str,
                    "args": vars(args),
                },
                ckpt_path,
            )
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stop: best_val_acc={best_val:.4f} @ epoch {best_epoch}")
                break

    if hist_epochs:
        (out_dir / "training_history.json").write_text(
            json.dumps(
                {
                    "epoch": hist_epochs,
                    "train_loss": hist_train_loss,
                    "val_acc": hist_val_acc,
                    "lr": hist_lr,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        save_training_curves(
            hist_epochs, hist_train_loss, hist_val_acc, out_dir / "training_curves.png"
        )

    if not ckpt_path.exists():
        raise RuntimeError(f"未找到训练产生的检查点: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    cm, (acc, p, r, f1) = confusion_and_macro(
        model, test_loader, device, num_classes=num_classes, use_amp=args.use_amp
    )
    fps = measure_fps(model, test_loader, device, use_amp=args.use_amp)
    print(f"Best val acc={ckpt['best_val_acc']:.4f} (epoch {ckpt['epoch']})")
    print(
        f"Test Acc={acc:.4f} macroP={p:.4f} macroR={r:.4f} "
        f"macroF1={f1:.4f} approx_fps={fps:.1f}"
    )
    np.save(out_dir / "confusion_test.npy", cm)
    names = ordered_class_names(id2str)
    save_confusion_matrix_paper_style(cm, names, out_dir / "confusion_matrix_test.png")
    (out_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                "overall_accuracy": acc,
                "macro_precision": p,
                "macro_recall": r,
                "macro_f1": f1,
                "approx_fps": fps,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
