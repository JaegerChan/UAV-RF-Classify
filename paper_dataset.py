"""
paper_dataset.py
================

本模块把 **大量 ``.mat`` 文件** 扩展为 可训练样本索引（每段 1,000,000 点、互不重叠），
并实现 ``torch.utils.data.Dataset``，在 ``__getitem__`` 中完成：

``磁盘读 IQ → STFT → (2,1024,1024) 张量``。

另见 ``CachedSpectrogramDataset``：读取 ``preprocess_stft_cache.py`` 离线写好的 ``.pt``，训练阶段不再做 STFT。

划分策略
--------
训练/验证/测试样本比例 **6∶2∶2**，且随机划分。
在类别不平衡时，**分层抽样（stratified）** 可使各折中机型比例接近全量分布；
若某类样本过少导致 ``sklearn`` 无法分层，则回退为 **全局随机打乱后按比例切片**
（仍满足 6∶2∶2 比例，但不再保证每折机型比例与总体严格一致）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from label_utils import label_id_for_path, parse_drone_type_key
from mat_iq_loader import get_rf_channel_length, load_rf_iq_segment
from paper_stft import paper_stft_two_channel

try:
    from sklearn.model_selection import train_test_split as _train_test_split
except ImportError:
    _train_test_split = None


@dataclass(frozen=True)
class SegmentRef:
    """
    一条训练/验证/测试样本的 **元信息**（不内联存储 IQ，避免内存爆炸）。

    字段含义
    --------
    path:
        ``.mat`` 文件路径。
    start:
        在该文件中从 ``start`` 开始连续读取 ``segment_len`` 个 IQ 点。
        论文要求样本之间 **不重叠**，因此 ``start`` 按 ``0, segment_len, 2*segment_len, ...`` 递增。
    label_id:
        该文件对应机型在 ``str2id`` 中的整数编号。
    """

    path: Path
    start: int
    label_id: int


def enumerate_segments(
    mat_files: Sequence[Path],
    str2id: Dict[str, int],
    segment_len: int,
    use_rf1: bool,
) -> List[SegmentRef]:
    """
    将每个 ``.mat`` 文件按固定长度 ``segment_len`` **无重叠切分**，得到 ``SegmentRef`` 列表。

    跳过规则
    --------
    若文件可用 IQ 长度小于 ``segment_len``，则该文件不产生样本（直接 ``continue``），
    避免读取不足长度时大量零填充稀释真实分布。

    复杂度提示
    ------------
    该函数只对每个文件查询 **长度元数据**（``get_rf_channel_length``），不读取完整 IQ，
    适合在上千个大文件场景下快速建立索引。
    """
    refs: List[SegmentRef] = []
    for p in mat_files:
        n = get_rf_channel_length(p, use_rf1=use_rf1)
        if n < segment_len:
            continue
        lid = label_id_for_path(p, str2id)
        # range 步长为 segment_len：保证同文件内样本边界不重叠，符合论文“任意两样本不重叠”。
        for start in range(0, n - segment_len + 1, segment_len):
            refs.append(SegmentRef(path=p, start=start, label_id=lid))
    return refs


class DroneRFaPaperMatDataset(Dataset):
    """
    PyTorch ``Dataset``：按需从 ``.mat`` 读取 IQ → STFT → 网络输入。

    注意
    ----
    ``__getitem__`` 每次都会访问磁盘并做 STFT，I/O 与 CPU 计算可能成为瓶颈；
    若训练速度不足，可考虑：缓存预处理谱图、使用更快的存储、或在 ``DataLoader`` 增加 ``num_workers``（Windows 上需谨慎）。
    """

    def __init__(
        self,
        segments: Sequence[SegmentRef],
        sample_rate: float,
        segment_len: int,
        use_rf1: bool,
        stft_window: str = "hann",
    ) -> None:
        self.segments = list(segments)
        self.sample_rate = float(sample_rate)
        self.segment_len = int(segment_len)
        self.use_rf1 = bool(use_rf1)
        self.stft_window = stft_window

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        seg = self.segments[idx]
        iq = load_rf_iq_segment(seg.path, seg.start, self.segment_len, use_rf1=self.use_rf1)
        x = paper_stft_two_channel(
            iq,
            sample_rate=self.sample_rate,
            window=self.stft_window,
        )
        return x, seg.label_id


@dataclass(frozen=True)
class CachedSpectrogramRef:
    """
    **离线 STFT 缓存** 中的一条样本索引：指向 ``torch.save`` 写入的 ``.pt`` 文件。

    与 ``SegmentRef`` 一样带有 ``label_id``，可直接送入 ``stratified_split_622`` 做 6∶2∶2 划分。
    """

    tensor_relpath: str
    label_id: int


class CachedSpectrogramDataset(Dataset):
    """
    从预处理目录读取 **已对齐 ResNet-18 的** ``(2,1024,1024)`` 特征，不再读 ``.mat``、不做 STFT。
    """

    def __init__(self, segments: Sequence[CachedSpectrogramRef], cache_root: Path) -> None:
        self.segments = list(segments)
        self.cache_root = Path(cache_root).resolve()

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        ref = self.segments[idx]
        path = self.cache_root / ref.tensor_relpath
        obj = torch.load(path, map_location="cpu", weights_only=False)
        x = obj["x"]
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        x = x.detach().float().contiguous()
        y = int(obj.get("label_id", ref.label_id))
        return x, y


def load_spectrogram_cache_bundle(
    cache_root: Path,
) -> Tuple[List[CachedSpectrogramRef], Dict[str, object], Dict[str, int], Dict[int, str]]:
    """
    读取 ``preprocess_stft_cache.py`` 生成的 ``cache_config.json`` + ``manifest.jsonl``。

    返回
    ----
    (refs, cfg, str2id, id2str)
        ``refs`` 顺序与预处理时 **全局样本序号** 一致，保证与 ``--seed`` 的 6∶2∶2 划分可复现对齐。
    """
    root = Path(cache_root).resolve()
    cfg_path = root / "cache_config.json"
    man_path = root / "manifest.jsonl"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"缺少缓存说明文件: {cfg_path}")
    if not man_path.is_file():
        raise FileNotFoundError(f"缺少 manifest.jsonl: {man_path}")
    cfg: Dict[str, object] = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw = cfg.get("str2id")
    if not isinstance(raw, dict):
        raise ValueError("cache_config.json 中 str2id 格式无效")
    str2id = {str(k): int(v) for k, v in raw.items()}
    id2str: Dict[int, str] = {i: k for k, i in str2id.items()}
    refs: List[CachedSpectrogramRef] = []
    with man_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            refs.append(CachedSpectrogramRef(tensor_relpath=str(o["tensor"]), label_id=int(o["label_id"])))
    return refs, cfg, str2id, id2str


def _random_split_622(segments: Sequence[Any], seed: int) -> Tuple[List[Any], List[Any], List[Any]]:
    """无 sklearn 或无法分层时：全局随机打乱后按 6∶2∶2 切片。"""
    segs = list(segments)
    rng = np.random.default_rng(seed)
    order = np.arange(len(segs), dtype=np.int64)
    rng.shuffle(order)
    n = len(order)
    n_train = int(round(n * 0.6))
    n_val = int(round(n * 0.2))
    n_train = max(1, min(n_train, n - 2))
    n_val = max(1, min(n_val, n - n_train - 1))
    n_test = n - n_train - n_val
    train_idx = order[:n_train].tolist()
    val_idx = order[n_train : n_train + n_val].tolist()
    test_idx = order[n_train + n_val : n_train + n_val + n_test].tolist()
    return [segs[i] for i in train_idx], [segs[i] for i in val_idx], [segs[i] for i in test_idx]


def stratified_split_622(
    segments: Sequence[Any],
    seed: int = 42,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """
    将 ``segments`` 划分为 **训练 60% / 验证 20% / 测试 20%**。

    实现细节
    --------
    1. 若 ``sklearn`` 可用且 **每个类别至少 2 个样本**，则：
       - 第一步：``train : temp = 60% : 40%``，``stratify`` 按 ``label_id``；
       - 第二步：``val : test = 50% : 50%`` 划分 ``temp``，仍在 ``temp`` 内分层。
    2. 否则走 **except** 分支：全局随机打乱索引，再按长度比例切三段。

    参数
    ----
    seed:
        随机种子，保证 **相同 segments 与 seed** 下划分可复现。
    """
    labels = np.array([s.label_id for s in segments], dtype=np.int64)
    _, counts = np.unique(labels, return_counts=True)

    if _train_test_split is None:
        return _random_split_622(segments, seed)

    try:
        if counts.min() < 2:
            raise ValueError("某类样本过少，无法分层划分")

        idx = np.arange(len(segments))
        train_idx, temp_idx = _train_test_split(
            idx, test_size=0.4, random_state=seed, stratify=labels
        )
        temp_labels = labels[temp_idx]
        val_idx, test_idx = _train_test_split(
            temp_idx, test_size=0.5, random_state=seed, stratify=temp_labels
        )
        segs = list(segments)
        return [segs[i] for i in train_idx], [segs[i] for i in val_idx], [segs[i] for i in test_idx]
    except (ValueError, TypeError, RuntimeError):
        return _random_split_622(segments, seed)


def summarize_segments(segments: Sequence[SegmentRef]) -> Dict[str, int]:
    """
    统计每个 ``T...`` 机型键对应多少条 **切片样本**（不是文件数）。

    用途：训练前快速检查类别分布是否极端不平衡、是否存在标注解析错误。
    """
    counts: Dict[str, int] = {}
    for s in segments:
        key = parse_drone_type_key(s.path.name)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: kv[0]))
