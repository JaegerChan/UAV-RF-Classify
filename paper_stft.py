"""
paper_stft.py
=============

将 IQ 片段转换为 二维时频特征图，并整理为 2 通道 × 1024 × 1024 的张量，作为 ResNet-18 的输入。

论文明确 参数
------------
- 窗函数长度 ``nperseg = 1024``；
- **滑动重复率 0.5**，即相邻窗有 50% 重叠 → ``hop = nperseg - noverlap = 512``；
- 网络输入形状 ``(C, H, W) = (2, 1024, 1024)``。

工程实现说明
------------
``scipy.signal.stft`` 输出的频率维长度通常为 ``nfft // 2 + 1``（例如 513），
时间维则与 IQ 长度、窗长、步长有关。**论文未给出**如何从 STFT 网格精确得到 ``1024×1024``，
本代码在得到幅度/相位两通道后，使用 **双线性插值** 将 ``(F, T)`` 规整到 ``(1024, 1024)``，
以便与 ``torchvision`` 的 ResNet 卷积模块尺寸对齐。
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import stft


def iq_complex_from_pairs(iq: np.ndarray) -> np.ndarray:
    """
    将 ``(L,2)`` 的实数 I/Q 组合成 **复基带序列** ``z = I + jQ``，供 STFT 使用。

    使用 ``float64`` 做组合是为了减轻长序列 STFT 的数值误差；最终谱图会再转回 ``float32``。
    """
    return iq[:, 0].astype(np.float64) + 1j * iq[:, 1].astype(np.float64)


def paper_stft_two_channel(
    iq: np.ndarray,
    sample_rate: float,
    nperseg: int = 1024,
    overlap_ratio: float = 0.5,
    nfft: int = 1024,
    out_size: int = 1024,
    window: str = "hann",
) -> torch.Tensor:
    """
    按论文设定做 STFT，并返回 ``torch.Tensor``，形状 ``(2, out_size, out_size)``。

    通道定义
    --------
    1. **幅度通道**：对 ``|Zxx|`` 取 ``log1p``，再做 **逐样本归一化**（减均值除方差 + min-max），
       抑制不同片段间绝对能量差异，突出结构纹理。
    2. **相位通道**：``angle(Zxx)`` 映射到 ``[0,1]``，避免相位环绕导致的不连续（除以 ``2π``）。

    参数
    ----
    sample_rate:
        论文采集 **100 MS/s**，默认由训练脚本传入 ``100e6``。
    overlap_ratio:
        论文 **滑动重复率 0.5** → ``hop ≈ nperseg * (1 - overlap_ratio)``。
    window:
        ``scipy.signal.stft`` 支持的窗名。论文 4.3 未重复窗类型；4.1 可视化示例使用汉明窗，
        可传 ``"hamming"`` 做对照实验。

    返回
    ----
    Tensor, dtype float32, shape ``(2, out_size, out_size)``
        可直接 ``batch`` 后送入 ``Conv2d(in_channels=2, ...)``。
    """
    if not (0.0 < overlap_ratio < 1.0):
        raise ValueError("overlap_ratio 应在 (0,1)")
    # hop：相邻 STFT 窗起点之间的样本间隔；overlap_ratio=0.5 → hop 约为窗长的一半。
    hop = int(round(nperseg * (1.0 - overlap_ratio)))
    if hop <= 0 or hop >= nperseg:
        raise ValueError("hop 计算非法，请检查 overlap_ratio / nperseg")

    noverlap = nperseg - hop
    z = iq_complex_from_pairs(iq)
    # boundary=None, padded=False：不在信号两端做对称填充，避免引入虚假边界能量。
    _, _, Zxx = stft(
        z,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        window=window,
        boundary=None,
        padded=False,
        return_onesided=False,
    )
    mag = np.log1p(np.abs(Zxx))
    ph = np.angle(Zxx)
    # 幅度：先标准化再拉伸到 [0,1]，有利于 CNN 训练稳定。
    mag = (mag - mag.mean()) / (mag.std() + 1e-6)
    mag_min, mag_max = float(mag.min()), float(mag.max())
    mag = (mag - mag_min) / (mag_max - mag_min + 1e-6)
    ph = (ph + np.pi) / (2.0 * np.pi)

    # 堆叠为 2 通道特征图：(2, F, T)
    x = np.stack([mag.astype(np.float32), ph.astype(np.float32)], axis=0)
    # interpolate 需要 NCHW：临时增加 batch 维
    t = torch.from_numpy(x).unsqueeze(0)
    t = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    return t.squeeze(0)


def _torch_stft_window(name: str, nperseg: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if name == "hann":
        return torch.hann_window(nperseg, periodic=False, device=device, dtype=dtype)
    if name == "hamming":
        return torch.hamming_window(nperseg, periodic=False, device=device, dtype=dtype)
    raise ValueError(f"GPU/torch STFT 当前仅支持 window='hann' 或 'hamming'，收到: {name!r}")


def paper_stft_two_channel_torch(
    iq: np.ndarray,
    sample_rate: float,
    device: Union[str, torch.device],
    nperseg: int = 1024,
    overlap_ratio: float = 0.5,
    nfft: int = 1024,
    out_size: int = 1024,
    window: str = "hann",
) -> torch.Tensor:
    """
    与 ``paper_stft_two_channel`` 相同的 **窗长 / 重叠率 / nfft / 后处理与插值**，
    但 STFT 使用 ``torch.stft`` 在 ``device`` 上计算（可用 **CUDA** 加速预处理）。

    说明
    ----
    ``sample_rate`` 仅为接口对齐；离散 STFT 系数不依赖该标量（与 SciPy 路径一致）。
    由于实现细节差异，与 ``scipy.signal.stft`` 结果 **非逐元素相等**；若需与旧版 CPU 缓存完全一致，请仍用 SciPy 路径。
    """
    _ = sample_rate  # 离散 STFT 与 fs 无关；保留参数以与 CPU 接口一致。
    if not (0.0 < overlap_ratio < 1.0):
        raise ValueError("overlap_ratio 应在 (0,1)")
    hop = int(round(nperseg * (1.0 - overlap_ratio)))
    if hop <= 0 or hop >= nperseg:
        raise ValueError("hop 计算非法，请检查 overlap_ratio / nperseg")

    dev = torch.device(device) if isinstance(device, str) else device
    dtype = torch.float32
    with torch.inference_mode():
        x = torch.as_tensor(iq, dtype=dtype, device=dev)
        z = torch.complex(x[:, 0], x[:, 1])
        win = _torch_stft_window(window, nperseg, dev, dtype)
        spec = torch.stft(
            z,
            n_fft=nfft,
            hop_length=hop,
            win_length=nperseg,
            window=win,
            center=False,
            return_complex=True,
            normalized=False,
        )
        mag = torch.log1p(torch.abs(spec))
        ph = torch.angle(spec)
        mag = (mag - mag.mean()) / (mag.std() + 1e-6)
        mag_min, mag_max = mag.min(), mag.max()
        mag = (mag - mag_min) / (mag_max - mag_min + 1e-6)
        ph = (ph + math.pi) / (2.0 * math.pi)
        feat = torch.stack([mag, ph], dim=0).unsqueeze(0)
        feat = F.interpolate(feat, size=(out_size, out_size), mode="bilinear", align_corners=False)
        return feat.squeeze(0).detach().float().cpu()
