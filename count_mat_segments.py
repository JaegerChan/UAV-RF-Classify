"""
count_mat_segments.py
=====================

不跑 STFT, 只扫描 ".mat", 读取 IQ 长度元数据, 统计

- 每个文件可切出多少段("segment_len", 无重叠, 与 "enumerate_segments" 一致)
- 总段数、总文件数、过短被跳过的文件数
- 按机型 "T..." 聚合的段数 / 文件数
- 可选: 用与 "train_paper.py" 相同的 "stratified_split_622" 预览 6:2:2 训练/验证/测试条数

用于对照论文中的样本规模(论文表格依赖作者当时的数据子集, 总数未必与你的磁盘数据一致)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from label_utils import build_label_mapping, collect_mat_files, parse_drone_type_key
from mat_iq_loader import get_rf_channel_length
from paper_dataset import enumerate_segments, stratified_split_622

_DEFAULT_DATA_ROOT = Path(__file__).resolve().parent / "DroneRFa"


def _segment_count(n: int, segment_len: int) -> int:
    if n < segment_len:
        return 0
    return (n - segment_len) // segment_len + 1


def main() -> None:
    """解析命令行，统计各 .mat 的切片数与 6:2:2 划分预览，可选写出 JSON。"""
    p = argparse.ArgumentParser(description="统计 .mat 按论文切片规则可产生的样本数(不跑 STFT)")
    p.add_argument(
        "--data-root",
        type=str,
        default=str(_DEFAULT_DATA_ROOT),
        help=f"含 .mat 的根目录(默认: {_DEFAULT_DATA_ROOT})",
    )
    p.add_argument("--no-recursive", action="store_true", help="仅扫描根目录一层")
    p.add_argument("--segment-len", type=int, default=1_000_000, help="与训练/预处理一致")
    p.add_argument("--use-rf1", action="store_true", help="用 RF1 通道长度(默认 RF0)")
    p.add_argument("--seed", type=int, default=42, help="6:2:2 预览划分使用的随机种子")
    p.add_argument(
        "--json-out",
        type=str,
        default="",
        help="若指定路径，则写入每个 .mat 的详细统计 JSON",
    )
    args = p.parse_args()

    root = Path(args.data_root)
    files = collect_mat_files(root, recursive=not args.no_recursive)
    if not files:
        raise SystemExit(f"未找到 .mat: {root}")

    str2id, _ = build_label_mapping(files)

    per_file: List[Dict[str, Any]] = []
    skipped_files = 0
    seg_by_key: Dict[str, int] = defaultdict(int)
    files_by_key: Dict[str, int] = defaultdict(int)

    for fp in files:
        n = get_rf_channel_length(fp, use_rf1=args.use_rf1)
        c = _segment_count(n, args.segment_len)
        key = parse_drone_type_key(fp.name)
        lid = str2id[key]
        per_file.append(
            {
                "path": str(fp.resolve()),
                "name": fp.name,
                "label_key": key,
                "label_id": lid,
                "iq_length": int(n),
                "num_segments": int(c),
            }
        )
        if c == 0:
            skipped_files += 1
        else:
            files_by_key[key] += 1
        seg_by_key[key] += c

    segments = enumerate_segments(files, str2id, args.segment_len, use_rf1=args.use_rf1)
    train_s, val_s, test_s = stratified_split_622(segments, seed=args.seed)

    total_seg = len(segments)
    print("=== DroneRFa 切片统计(无 STFT)===")
    print(f"data_root      : {root.resolve()}")
    print(f"recursive      : {not args.no_recursive}")
    print(f"segment_len    : {args.segment_len}")
    print(f"use_rf1        : {args.use_rf1}")
    print(f"seed (6:2:2)   : {args.seed}")
    print(f".mat 文件数    : {len(files)}")
    print(f"过短跳过文件数 : {skipped_files}  (IQ 长度 < segment_len, 不产生样本)")
    print(f"机型类数       : {len(str2id)}")
    print(f"总样本段数     : {total_seg}")
    print()
    print("--- 6:2:2 预览(与 train_paper 相同 stratified_split_622)---")
    print(f"训练 : {len(train_s)}")
    print(f"验证 : {len(val_s)}")
    print(f"测试 : {len(test_s)}")
    print(f"合计 : {len(train_s) + len(val_s) + len(test_s)}")
    print()

    # 按 T 键排序打印聚合
    print("--- 按机型 T 聚合(段数 / 至少有一段样本的文件数)---")
    for key in sorted(seg_by_key.keys()):
        print(f"  {key:12s}  segments={seg_by_key[key]:6d}  files_with_segments={files_by_key[key]:5d}")

    if args.json_out:
        out = {
            "data_root": str(root.resolve()),
            "segment_len": args.segment_len,
            "use_rf1": args.use_rf1,
            "recursive": not args.no_recursive,
            "seed": args.seed,
            "num_mat_files": len(files),
            "skipped_short_files": skipped_files,
            "num_classes": len(str2id),
            "str2id": str2id,
            "total_segments": total_seg,
            "split_preview": {
                "train": len(train_s),
                "val": len(val_s),
                "test": len(test_s),
            },
            "segments_by_label_key": dict(sorted(seg_by_key.items())),
            "files_with_segments_by_label_key": dict(sorted(files_by_key.items())),
            "per_file": per_file,
        }
        outp = Path(args.json_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print()
        print(f"已写入 JSON: {outp.resolve()}")


if __name__ == "__main__":
    main()
