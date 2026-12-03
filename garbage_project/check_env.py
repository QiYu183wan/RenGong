# -*- coding: utf-8 -*-
"""环境诊断脚本：检查 Python、依赖、TensorFlow GPU 与项目目录状态。"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("=" * 62)
    print("环境诊断")
    print("=" * 62)
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    print(f"操作系统    : {platform.platform()}")
    print(f"处理器      : {platform.processor() or '未知'}")

    print("\n主要依赖：")
    for pkg in ("numpy", "scikit-learn", "opencv-python-headless", "Pillow",
                "matplotlib", "joblib", "streamlit", "tensorflow", "keras"):
        try:
            from importlib.metadata import version
            print(f"  {pkg:24s}: {version(pkg)}")
        except Exception:
            print(f"  {pkg:24s}: 未安装")

    print("\nTensorFlow 设备：")
    try:
        import tensorflow as tf
        print(f"  TensorFlow 版本 : {tf.__version__}")
        print(f"  是否 CUDA 构建  : {tf.test.is_built_with_cuda()}")
        gpus = tf.config.list_physical_devices("GPU")
        print(f"  GPU 设备        : {[d.name for d in gpus] if gpus else '无（将使用 CPU）'}")
        if not gpus:
            print("  提示            : Windows 原生 TensorFlow 2.11+ 仅支持 CPU；GPU 训练请使用 WSL2。")
    except Exception as exc:
        print(f"  TensorFlow 不可用: {type(exc).__name__}: {exc}")
        print("  请执行: python -m pip install -r requirements.txt")

    print("\n项目目录：")
    for name in ("dataset", "models", "output"):
        path = ROOT / name
        print(f"  {name:8s}: {'存在' if path.exists() else '不存在'}  {path}")
    counts = ROOT / "dataset" / "dataset_counts.csv"
    if counts.exists():
        print(f"\n数据统计文件: {counts}")
    else:
        print("\n数据尚未生成，可执行: python generate_dataset.py --seed 42")
    print("=" * 62)


if __name__ == "__main__":
    main()
