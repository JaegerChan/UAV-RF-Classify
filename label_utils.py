"""
label_utils.py
==============
文件名标签解析

每个``.mat``文件名携带三类属性——机型``T`、探测距离``D`、片段序号``S``，
以 ``大写字母前缀 + 二进制串`` 编码，段与段之间用 ``_`` 分隔。

本代码的 多类分类标签 仅使用 机型字段 ``T...``（到第一个 ``_`` 为止），
例如 ``T0010_D01_S1110.mat`` → 标签键 ``T0010``（DJI Phantom 4 Pro）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

# 只匹配文件名开头的 T 字段：必须是 T + 若干 0/1 + 下划线，避免误匹配路径中其它片段。
_T_PATTERN = re.compile(r"^T([01]+)_", re.IGNORECASE)


def parse_drone_type_key(filename: str) -> str:
    """
    从文件名解析出 机型标签键（T前缀字段）
    """
    name = Path(filename).name  # 只取最后一段文件名，忽略目录前缀
    m = _T_PATTERN.match(name)
    if not m:
        raise ValueError(f"无法从文件名解析 T 标签: {name}")
    bits = m.group(1)  # 括号捕获：T 后面的二进制串（不含 T 本身）
    return f"T{bits}"


def collect_mat_files(root: Path, recursive: bool = True) -> List[Path]:
    """
    在给定根目录下收集所有 .mat 文件的绝对/相对路径列表。

    参数
    ----
    root:
        数据根目录。
    recursive:
        - True：使用 ``rglob("*.mat")`` **递归**子文件夹（适合大规模数据集分散存储）。
        - False：只在 ``root`` 这一层 ``glob``（适合所有文件平铺在一个目录）。

    返回
    ----
    List[Path]
        排序后的路径列表。排序保证多次运行 **遍历顺序稳定**，便于复现实验日志。
    """
    root = Path(root)
    if recursive:
        return sorted(root.rglob("*.mat"))
    return sorted(root.glob("*.mat"))


def build_label_mapping(files: List[Path]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    根据当前扫描到的所有 ``.mat`` 文件，构建 字符串标签 → 整数类别 id 的双向映射。

    说明
    ----
    - 类别集合完全由 文件名中出现过的 ``T...`` 决定；若某机型文件缺失，则不会出现在类别表中。
    - ``sorted(keys)`` 保证 相同文件集合 下类别编号 跨机器一致（只要文件列表一致）。

    参数
    ----
    files:
        ``collect_mat_files`` 的输出。

    返回
    ----
    (str2id, id2str)
        - ``str2id``: 例如 ``{"T0000": 0, "T0001": 1, ...}``
        - ``id2str``: 反向表，用于保存 checkpoint、打印混淆矩阵坐标轴标签等。
    """
    keys = sorted({parse_drone_type_key(p.name) for p in files})
    str2id = {k: i for i, k in enumerate(keys)}
    id2str = {i: k for k, i in str2id.items()}
    return str2id, id2str


def label_id_for_path(path: Path, str2id: Dict[str, int]) -> int:
    """
    给定 .mat路径与已构建的 str2id，返回 整数类别 id。

    典型调用链
    ----------
    ``build_label_mapping`` → 得到 ``str2id`` → 对每个样本文件调用本函数得到 ``label_id``，
    再交给 ``torch.nn.CrossEntropyLoss`` 使用（目标值为 ``[0, num_classes)`` 的 ``long`` 张量）。
    """
    key = parse_drone_type_key(path.name)
    return str2id[key]
