"""
paper_plotting.py
=================

训练结束后的 **结果图**：损失/验证准确率随 epoch 变化、带行列召回/精确率边注的 **混淆矩阵**（风格接近论文图）。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def _setup_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save_training_curves(
    epochs: Sequence[int],
    train_losses: Sequence[float],
    val_accs: Sequence[float],
    out_path: Path,
) -> None:
    """将 ``train_loss`` 与 ``val_acc`` 随 epoch 变化保存为一张 PNG（上下两个子图）。"""
    _setup_chinese_font()
    out_path = Path(out_path)
    ep = list(epochs)
    tl = list(train_losses)
    va = list(val_accs)
    if len(ep) != len(tl) or len(ep) != len(va) or not ep:
        raise ValueError("epochs / train_losses / val_accs 长度须一致且非空")

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    axes[0].plot(ep, tl, color="#1f77b4", linewidth=1.5, marker="o", markersize=3)
    axes[0].set_ylabel("训练损失")
    axes[0].set_title("训练过程曲线")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].plot(ep, va, color="#2ca02c", linewidth=1.5, marker="o", markersize=3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("验证集准确率")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_confusion_matrix_paper_style(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: Path,
    *,
    caption: str = "图 基于 ResNet-18 模型的无人机信号识别混淆矩阵（测试集）",
) -> None:
    """
    绘制 ``cm[true, pred]`` 风格的混淆矩阵：主网格 + 右侧按行召回/错分率 + 下方按列精确率/错分率。

    对角格：深蓝底白字；非对角：白底黑字。零误分格可不显示数字。
    """
    _setup_chinese_font()
    out_path = Path(out_path)
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("cm 须为方阵")
    c = cm.shape[0]
    if len(class_names) != c:
        raise ValueError("class_names 长度须与类别数一致")

    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    diag = np.diag(cm)
    recall = np.divide(diag, row_sum, out=np.zeros(c), where=row_sum > 0)
    precision = np.divide(diag, col_sum, out=np.zeros(c), where=col_sum > 0)
    err_r = (1.0 - recall) * 100.0
    err_p = (1.0 - precision) * 100.0

    # 画布随类别数缩放，避免字叠在一起
    fig_w = min(28, max(10.0, c * 0.42 + 3.5))
    fig_h = min(22, max(8.5, c * 0.38 + 3.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, c + 2)
    ax.set_ylim(c + 2, 0)
    ax.set_aspect("equal")
    ax.axis("off")

    blue = "#4a7ab8"
    pink = "#e8b4b4"
    diag_bg = "#1f4e79"

    fs = max(5.5, min(9.0, 130 / max(c, 1)))
    fs_small = fs * 0.85

    def cell_rect(x: float, y: float, w: float, h: float, face: str, ec: str = "black", lw: float = 0.6) -> None:
        ax.add_patch(mpatches.Rectangle((x, y), w, h, facecolor=face, edgecolor=ec, linewidth=lw))

    # 主 C×C
    for i in range(c):
        for j in range(c):
            v = int(cm[i, j])
            if i == j:
                cell_rect(j, i, 1, 1, diag_bg)
                ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", color="white", fontsize=fs)
            else:
                cell_rect(j, i, 1, 1, "white")
                ax.text(j + 0.5, i + 0.5, "" if v == 0 else str(v), ha="center", va="center", color="black", fontsize=fs)

    # 右侧：召回、错分率（按真实类行）
    for i in range(c):
        cell_rect(c, i, 1, 1, blue)
        ax.text(c + 0.5, i + 0.5, f"{recall[i] * 100:.1f}%", ha="center", va="center", color="white", fontsize=fs_small)
        cell_rect(c + 1, i, 1, 1, pink)
        ax.text(c + 1.5, i + 0.5, f"{err_r[i]:.1f}%", ha="center", va="center", color="black", fontsize=fs_small)

    # 下方：精确率、错分率（按预测类列）
    for j in range(c):
        cell_rect(j, c, 1, 1, blue)
        ax.text(j + 0.5, c + 0.5, f"{precision[j] * 100:.1f}%", ha="center", va="center", color="white", fontsize=fs_small)
        cell_rect(j, c + 1, 1, 1, pink)
        ax.text(j + 0.5, c + 1.5, f"{err_p[j]:.1f}%", ha="center", va="center", color="black", fontsize=fs_small)

    # 右下角 2×2 留白格
    cell_rect(c, c, 1, 1, "#f5f5f5")
    cell_rect(c + 1, c, 1, 1, "#f5f5f5")
    cell_rect(c, c + 1, 1, 1, "#f5f5f5")
    cell_rect(c + 1, c + 1, 1, 1, "#f5f5f5")

    # 左侧：真实类名 + 轴标题
    ax.text(-0.6, c / 2, "真实类", ha="right", va="center", fontsize=11, rotation=90)
    for i, name in enumerate(class_names):
        ax.text(-0.04, i + 0.5, name, ha="right", va="center", fontsize=max(4.5, fs - 1.5))

    # 下方：预测类名（放在最下面一行之下）
    name_fs = max(4.5, fs - 1.5)
    for j, name in enumerate(class_names):
        ax.text(j + 0.5, c + 2.12, name, ha="right", va="top", rotation=45, fontsize=name_fs)
    ax.text(c / 2, c + 2.55, "预测类", ha="center", va="top", fontsize=11)

    ax.text(c + 0.5, c + 2.55, "召回率", ha="center", va="top", fontsize=9)
    ax.text(c + 1.5, c + 2.55, "错分率", ha="center", va="top", fontsize=9)
    ax.text(-0.6, c + 0.5, "精确率", ha="right", va="center", fontsize=9, rotation=90)
    ax.text(-0.6, c + 1.5, "错分率", ha="right", va="center", fontsize=9, rotation=90)

    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=10)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def ordered_class_names(id2str: dict) -> List[str]:
    """按类别 id 0..C-1 顺序取出名称列表。"""
    if not id2str:
        return []
    keys = sorted(int(k) for k in id2str.keys())
    return [str(id2str[k]) for k in keys]
