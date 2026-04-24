"""
preprocess_stft_cache.py
========================

**第一步：离线预处理**

将 ``DroneRFa``（``--data-root``）下所有 ``.mat`` 按论文第 4.3 节设定：

- 每 **1,000,000** 个采样点为一个样本，同文件内 无重叠 切分；
- STFT：窗长 ``nperseg=1024``、**滑动重复率 0.5**（与 ``paper_stft.py`` 一致）；
- 输出 ResNet-18 输入形状 ``(2, 1024, 1024)`` 的 ``float32`` 张量。

生成目录结构（``--output-dir``）::

    cache_config.json   # 参数与标签表，供训练校验
    manifest.jsonl      # 每行一条样本元数据（顺序 = 全局样本下标）
    tensors/00000000.pt # torch.save({"x","label_id","mat","start"}, ...)

训练时使用::

    py -3 train_paper.py --spectrogram-cache <同上 output-dir> ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from label_utils import build_label_mapping, collect_mat_files
from mat_iq_loader import H5MatSegmentReader
from paper_dataset import enumerate_segments
from paper_stft import paper_stft_two_channel, paper_stft_two_channel_torch

_DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "DroneRFa"


def main() -> None:
    parser = argparse.ArgumentParser(description="DroneRFa：.mat → (2,1024,1024) STFT 离线缓存")
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(_DEFAULT_DATA_ROOT),
        help="含 .mat 的根目录（默认与本脚本同级的 DroneRFa）",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="预处理结果输出根目录")
    parser.add_argument("--no-recursive", action="store_true", help="仅扫描根目录一层")
    parser.add_argument("--segment-len", type=int, default=1_000_000, help="论文：每样本采样点数")
    parser.add_argument("--sample-rate", type=float, default=100e6, help="论文采集：100 MS/s")
    parser.add_argument("--use-rf1", action="store_true", help="读取 RF1_I/Q（默认 RF0）")
    parser.add_argument(
        "--stft-window",
        type=str,
        default="hann",
        help="STFT 窗名（与 train_paper.py / paper_stft 一致）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="若目标 .pt 已存在则跳过该样本（断点续跑；仍重写 manifest 与 cache_config）",
    )
    parser.add_argument(
        "--stft-device",
        type=str,
        default="cpu",
        choices=("cpu", "cuda"),
        help="cpu：SciPy STFT（与早期版本一致）；cuda：torch.stft 在 GPU 上算（需 CUDA，结果与 SciPy 非逐元素相等）",
    )
    args = parser.parse_args()

    if args.stft_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --stft-device cuda 但 torch.cuda.is_available() 为 False。")

    root = Path(args.data_root)
    out = Path(args.output_dir).resolve()
    tens_dir = out / "tensors"
    tens_dir.mkdir(parents=True, exist_ok=True)

    files = collect_mat_files(root, recursive=not args.no_recursive)
    if not files:
        raise RuntimeError(f"未找到 .mat 文件: {root}")

    str2id, id2str = build_label_mapping(files)
    segments = enumerate_segments(files, str2id, args.segment_len, use_rf1=args.use_rf1)
    if not segments:
        raise RuntimeError("没有可用样本：请检查 .mat 是否包含 RF0_I/RF0_Q 且长度>=segment_len")

    manifest_lines: list[dict] = []
    n_skipped = 0
    mat_reader = H5MatSegmentReader()
    try:
        for idx, seg in enumerate(tqdm(segments, desc="STFT 缓存")):
            rel = f"tensors/{idx:08d}.pt"
            dst = out / rel
            if args.resume and dst.is_file():
                n_skipped += 1
            else:
                iq = mat_reader.load_segment(seg.path, seg.start, args.segment_len, use_rf1=args.use_rf1)
                if args.stft_device == "cuda":
                    x = paper_stft_two_channel_torch(
                        iq,
                        sample_rate=args.sample_rate,
                        device=torch.device("cuda"),
                        window=args.stft_window,
                    )
                else:
                    x = paper_stft_two_channel(
                        iq,
                        sample_rate=args.sample_rate,
                        window=args.stft_window,
                    )
                torch.save(
                    {
                        "x": x.cpu().float().contiguous(),
                        "label_id": int(seg.label_id),
                        "mat": str(seg.path.resolve()),
                        "start": int(seg.start),
                    },
                    dst,
                )
            manifest_lines.append(
                {
                    "idx": idx,
                    "tensor": rel,
                    "label_id": int(seg.label_id),
                    "mat": str(seg.path.resolve()),
                    "start": int(seg.start),
                }
            )
    finally:
        mat_reader.close()

    cfg = {
        "version": 1,
        "segment_len": int(args.segment_len),
        "sample_rate": float(args.sample_rate),
        "use_rf1": bool(args.use_rf1),
        "stft_window": str(args.stft_window),
        "overlap_ratio": 0.5,
        "nperseg": 1024,
        "nfft": 1024,
        "out_size": 1024,
        "str2id": str2id,
        "id2str": {str(i): v for i, v in id2str.items()},
        "num_mat_files": len(files),
        "num_samples": len(segments),
        "data_root": str(root.resolve()),
        "resume_skipped_existing": int(n_skipped) if args.resume else 0,
        "stft_backend": "torch_cuda" if args.stft_device == "cuda" else "scipy_cpu",
    }
    (out / "cache_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    man_path = out / "manifest.jsonl"
    with man_path.open("w", encoding="utf-8") as mf:
        for row in manifest_lines:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"完成：样本数={len(segments)}，输出目录={out}")
    if args.resume and n_skipped:
        print(f"（resume）已存在而跳过的文件数：{n_skipped}")


if __name__ == "__main__":
    main()
