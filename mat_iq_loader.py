"""
mat_iq_loader.py
==================
从.mat文件中读取 I/Q 基带序列。

论文第 2 节说明:每个 .mat 内包含 4 路数据:
RF0_I, RF0_Q, RF1_I, RF1_Q对应 USRP 两路射频通道的同相/正交分量,
存储为 双精度浮点 (float64)

读取策略
--------
1. 优先使用 h5py:MATLAB v7.3(基于 HDF5)的大文件适合按切片读取,避免整文件进内存。
2. 回退 scipy.io.loadmat: 旧版 MAT 文件; 若文件很大,首次读取可能较慢。

形状处理
--------
MATLAB 常把向量存成 (1, N)、(N, 1) 或 (2, N)(两列分别为 I/Q)等,
_transpose_if_needed 负责把 时间轴在第二维 的常见布局转成形如 (N,) 的一维序列,
便于后续按 start:start+length 连续切片
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore[misc, assignment]

import scipy.io as sio


def _h5_dataset_shape(ds: Any) -> Tuple[int, ...]:
    """
    仅对 h5py.Dataset 返回 shape(转为 int 元组)。
    Group 等类型抛出 TypeErro, 供 get_rf_channel_length 走回退分支;
    同时把 .shape 访问限制在 isinstance 分支内，避免静态分析误报。
    """
    if h5py is None:
        raise TypeError("h5py 不可用")
    if isinstance(ds, h5py.Dataset):
        return tuple(int(x) for x in ds.shape)
    raise TypeError("RF 通道须为 HDF5 Dataset, 不能为 Group")


def _h5_flat_len(ds: Any) -> Optional[int]:
    """与 _read_h5_channel_flat_segment 支持的布局一致时的逻辑长度; 不支持则 None。"""
    if h5py is None or not isinstance(ds, h5py.Dataset):
        return None
    sh = ds.shape
    if ds.ndim == 1:
        return int(sh[0])
    if ds.ndim == 2 and sh[0] == 1:
        return int(sh[1])
    if ds.ndim == 2 and sh[1] == 1:
        return int(sh[0])
    if ds.ndim == 2 and sh[0] in (2, 4) and sh[1] > sh[0]:
        return None
    return None


def _read_h5_channel_flat_segment(ds: Any, start: int, end: int) -> Optional[np.ndarray]:
    """
    按与 load_rf_iq_segment 相同的 _transpose_if_needed + reshape(-1)
    语义，从 HDF5 dataset 读出 [start:end) 的一维片段(float64)。

    对 **(2,N)/(4,N)** 等需整表转置再展平的情形返回 None, 由上层走全量读取。
    """
    if h5py is None or not isinstance(ds, h5py.Dataset):
        return None
    sh = ds.shape
    if ds.ndim == 1:
        axis_len = int(sh[0])
        if end > axis_len:
            end = axis_len
        if start >= axis_len:
            return np.array([], dtype=np.float64)
        return np.asarray(ds[start:end], dtype=np.float64)
    if ds.ndim == 2 and sh[0] == 1:
        axis_len = int(sh[1])
        if end > axis_len:
            end = axis_len
        if start >= axis_len:
            return np.array([], dtype=np.float64)
        return np.asarray(ds[0, start:end], dtype=np.float64)
    if ds.ndim == 2 and sh[1] == 1:
        axis_len = int(sh[0])
        if end > axis_len:
            end = axis_len
        if start >= axis_len:
            return np.array([], dtype=np.float64)
        return np.asarray(ds[start:end, 0], dtype=np.float64)
    if ds.ndim == 2 and sh[0] in (2, 4) and sh[1] > sh[0]:
        return None
    return None


def _try_load_rf_iq_segment_h5_sliced(
    path: Path,
    start: int,
    length: int,
    ki: str,
    kq: str,
    f: Optional[Any] = None,
) -> Optional[np.ndarray]:
    """
    仅对 MATLAB v7.3(HDF5)且布局为 1D / (1,N)/(N,1) 的 I、Q 变量做 切片读, 成功则返回 (length, 2) float32, 否则 None。
    """
    if h5py is None:
        return None

    path = Path(path)
    if not path.is_file() or not h5py.is_hdf5(path):
        return None

    close_after = False
    if f is None:
        f = h5py.File(path, "r")
        close_after = True
    try:
        if ki not in f or kq not in f:
            return None
        di, dq = f[ki], f[kq]
        len_i, len_q = _h5_flat_len(di), _h5_flat_len(dq)
        if len_i is None or len_q is None:
            return None
        n = min(len_i, len_q)
        if start >= n:
            raise IndexError(f"{path}: start={start} 超出信号长度 {n}")
        end_idx = min(n, start + length)
        seg_i = _read_h5_channel_flat_segment(di, start, end_idx)
        seg_q = _read_h5_channel_flat_segment(dq, start, end_idx)
        if seg_i is None or seg_q is None:
            return None
        if seg_i.size < length:
            pad = length - seg_i.size
            seg_i = np.pad(seg_i, (0, pad), mode="constant")
            seg_q = np.pad(seg_q, (0, pad), mode="constant")
        return np.stack([seg_i, seg_q], axis=1).astype(np.float32)
    finally:
        if close_after:
            f.close()


def _load_rf_iq_segment_legacy(
    path: Path,
    start: int,
    length: int,
    use_rf1: bool,
) -> np.ndarray:
    ki, kq = rf_channel_keys(use_rf1)
    data = load_mat_variables(path, (ki, kq))
    i = _transpose_if_needed(np.asarray(data[ki], dtype=np.float64))
    q = _transpose_if_needed(np.asarray(data[kq], dtype=np.float64))
    if i.ndim != 1:
        i = i.reshape(-1)
    if q.ndim != 1:
        q = q.reshape(-1)

    n = min(i.size, q.size)
    if start >= n:
        raise IndexError(f"{path}: start={start} 超出信号长度 {n}")
    end = min(n, start + length)
    seg_i = i[start:end]
    seg_q = q[start:end]
    if seg_i.size < length:
        pad = length - seg_i.size
        seg_i = np.pad(seg_i, (0, pad), mode="constant")
        seg_q = np.pad(seg_q, (0, pad), mode="constant")
    return np.stack([seg_i, seg_q], axis=1).astype(np.float32)


class H5MatSegmentReader:
    """
    预处理等 顺序扫描 场景下复用 h5py.File, 避免对同一 .mat 重复 open,
    并与 _try_load_rf_iq_segment_h5_sliced 配合做切片读。
    """

    def __init__(self) -> None:
        """当前打开的 .mat 路径与 h5py.File 句柄；懒打开，见 load_segment。"""
        self._path: Optional[Path] = None
        self._f: Optional[Any] = None

    def close(self) -> None:
        """关闭已打开的 HDF5 文件并清空内部状态。"""
        if self._f is not None:
            self._f.close()
            self._f = None
        self._path = None

    def load_segment(self, path: Path, start: int, length: int, use_rf1: bool) -> np.ndarray:
        """读一段 IQ(优先 HDF5 切片 + 句柄复用，失败则 _load_rf_iq_segment_legacy)。"""
        path = Path(path)
        ki, kq = rf_channel_keys(use_rf1)
        if h5py is None:
            self.close()
            return _load_rf_iq_segment_legacy(path, start, length, use_rf1)

        if not path.is_file() or not h5py.is_hdf5(path):
            self.close()
            return _load_rf_iq_segment_legacy(path, start, length, use_rf1)

        if self._path != path:
            self.close()
            self._path = path
            self._f = h5py.File(path, "r")

        assert self._f is not None
        fast = _try_load_rf_iq_segment_h5_sliced(path, start, length, ki, kq, f=self._f)
        if fast is not None:
            return fast
        self.close()
        return _load_rf_iq_segment_legacy(path, start, length, use_rf1)


def _transpose_if_needed(arr: np.ndarray) -> np.ndarray:
    """
    若数组呈现 (2, N) 或 (4, N) 且 N 明显更大，则认为是 MATLAB 列向量拼接，
    转置为 (N, 2) 或 (N, 4) 后再 reshape(-1) 前的中间形态。

    若不是上述情况，则原样返回 ascontiguousarray, 避免后续切片产生非连续内存拷贝。
    """
    if arr.ndim == 2 and arr.shape[0] in (2, 4) and arr.shape[1] > arr.shape[0]:
        return np.ascontiguousarray(arr.T)
    return np.ascontiguousarray(arr)


def load_mat_variables(path: Path, var_names: Tuple[str, ...]) -> dict:
    """
    从 .mat 读取 指定变量名 到内存中的 numpy.ndarray。

    设计原因
    --------
    - 只读 RF0_I 等少量变量, 避免把无关结构体、元数据全部加载进来(对 scipy 路径尤其重要)。
    - 统一返回 dict[str, ndarray], 上层代码无需关心底层是 HDF5 还是旧 MAT。

    异常
    ----
    KeyError
        文件中缺少某个变量名。
    """
    path = Path(path)
    h5_fail: Optional[BaseException] = None
    if h5py is not None:
        try:
            # MATLAB v7.3: 底层是 HDF5。此处一次性读入变量(对大文件仍可能占内存, 但比整包 loadmat 更可控)。
            with h5py.File(path, "r") as f:
                out = {}
                for name in var_names:
                    if name not in f:
                        raise KeyError(f"{path} 缺少变量 {name}")
                    out[name] = np.array(f[name][:])
                return out
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, MemoryError) as exc:
            h5_fail = exc

    mat = sio.loadmat(str(path), variable_names=list(var_names))
    out = {}
    for name in var_names:
        if name not in mat:
            if h5_fail is not None:
                raise KeyError(f"{path} 缺少变量 {name} (scipy 读取)") from h5_fail
            raise KeyError(f"{path} 缺少变量 {name} (scipy 读取)") from None
        out[name] = np.asarray(mat[name])
    return out


def rf_channel_keys(use_rf1: bool) -> Tuple[str, str]:
    """返回当前要使用的射频通道在 .mat 中的 I/Q 变量名对。"""
    return ("RF1_I", "RF1_Q") if use_rf1 else ("RF0_I", "RF0_Q")


def get_rf_channel_length(path: Path, use_rf1: bool = False) -> int:
    """
    返回所选射频通道 可用的 IQ 对齐长度(I、Q 取最小公共长度)。

    用途
    ----
    - enumerate_segments 在切分 1,000,000 点样本前, 需要知道每个文件最多能切多少段;
    - 对 HDF5 文件, 优先用 shape 推断长度, 避免为求长度而整表读入。
    """
    ki, kq = rf_channel_keys(use_rf1)
    if h5py is None:
        data = load_mat_variables(path, (ki, kq))
        i = _transpose_if_needed(np.asarray(data[ki]))
        q = _transpose_if_needed(np.asarray(data[kq]))
        i = i.reshape(-1)
        q = q.reshape(-1)
        return int(min(i.size, q.size))

    try:
        with h5py.File(path, "r") as f:
            if ki not in f or kq not in f:
                raise KeyError("缺少 RF 通道变量")
            si = _h5_dataset_shape(f[ki])
            sq = _h5_dataset_shape(f[kq])
            # 兼容 (N,)、(1,N)、(N,1) 等：用元素总数近似“时间样本数”
            li = int(np.prod(si))
            lq = int(np.prod(sq))
            return min(li, lq)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, MemoryError):
        # 回退：HDF5 元数据路径失败时(打不开文件、非 Dataset、缺变量等),
        # 读入变量后展平再取 min —— 对大文件可能慢, 但兼容性最好。
        data = load_mat_variables(path, (ki, kq))
        i = _transpose_if_needed(np.asarray(data[ki]))
        q = _transpose_if_needed(np.asarray(data[kq]))
        i = i.reshape(-1)
        q = q.reshape(-1)
        return int(min(i.size, q.size))


def load_rf_iq_segment(
    path: Path,
    start: int,
    length: int,
    use_rf1: bool = False,
) -> np.ndarray:
    """
    从 .mat 中读取一段连续的 I/Q, 返回 float32 数组, 形状 (length, 2)。

    参数
    ----
    start:
        起始采样点索引(闭区间左端), 与论文“样本互不重叠”的切片策略对应。
    length:
        每个训练样本包含的 IQ 点数; 论文为 1 000 000。
    use_rf1:
        False(默认)使用 RF0_*, 对应论文采集流程中 通道一 为主采集链路;
        True 则读取 RF1_*, 便于做 双通道对照实验。

    返回
    ----
    ndarray, shape (length, 2)
        [:,0] 为 I 路, [:,1] 为 Q 路。若文件尾部不足 length, 末尾 零填充,
        正常情况下论文数据每段远大于 length, 不会触发填充。

    异常
    ----
    IndexError
        start 超出可用长度。
    """
    ki, kq = rf_channel_keys(use_rf1)
    fast = _try_load_rf_iq_segment_h5_sliced(path, start, length, ki, kq, None)
    if fast is not None:
        return fast
    return _load_rf_iq_segment_legacy(path, start, length, use_rf1)
