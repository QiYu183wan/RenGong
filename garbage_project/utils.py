# -*- coding: utf-8 -*-
"""公共工具：随机种子、指标计算、混淆矩阵/错误案例绘图、环境信息记录。"""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"
REPORT_DIR = PROJECT_ROOT / "report"

CLASS_NAMES = ["recyclable", "kitchen", "hazardous", "other"]
CLASS_CN = {
    "recyclable": "可回收物",
    "kitchen": "厨余垃圾",
    "hazardous": "有害垃圾",
    "other": "其他垃圾",
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_global_seed(seed: int = 42) -> None:
    """统一 Python / NumPy 随机种子；若已安装 TensorFlow 也一并设置。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf  # noqa: F401  仅在已安装时生效
        tf.random.set_seed(seed)
    except ImportError:
        pass


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:  # pragma: no cover - 仅用于环境信息展示
        return "未安装"


def environment_info() -> dict:
    """收集运行环境信息，用于记录实验可复现条件。"""
    info = {
        "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {
            "numpy": package_version("numpy"),
            "scikit-learn": package_version("scikit-learn"),
            "pandas": package_version("pandas"),
            "opencv-python-headless": package_version("opencv-python-headless"),
            "Pillow": package_version("Pillow"),
            "matplotlib": package_version("matplotlib"),
            "streamlit": package_version("streamlit"),
            "joblib": package_version("joblib"),
            "tensorflow": package_version("tensorflow"),
        },
    }
    try:
        import tensorflow as tf
        info["tensorflow"] = {
            "version": tf.__version__,
            "built_with_cuda": bool(tf.test.is_built_with_cuda()),
            "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        }
    except Exception as exc:  # 未安装或初始化失败
        info["tensorflow"] = {"version": None, "error": f"{type(exc).__name__}: {exc}"}
    return info


def macro_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> dict:
    """计算 Accuracy 与宏平均 Precision/Recall/F1（统一 labels=0..n-1）。"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    labels = list(range(n_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i in labels
        },
        "n_samples": int(len(y_true)),
    }


def top_k_accuracy(probs: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Top-k 准确率。probabilities 形状为 (N, C)。"""
    k = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    hits = np.any(topk == y_true.reshape(-1, 1), axis=1)
    return float(np.mean(hits))


def plot_confusion_matrix(cm: np.ndarray, out_path: str | Path, title: str,
                          class_cn: dict[str, str] | None = None) -> None:
    """绘制带数值标注的混淆矩阵。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_font()
    class_cn = class_cn or CLASS_CN
    labels = [f"{i}\n{class_cn[c]}" for i, c in enumerate(CLASS_NAMES)]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(items: list[dict], out_path: str | Path, title: str,
                       max_items: int = 8) -> None:
    """绘制误分类案例：图片 + 真实/预测/置信度。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2

    from features import load_bgr

    configure_matplotlib_font()
    if not items:
        return
    items = items[:max_items]
    cols = 4
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0), dpi=130)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, item in zip(axes, items):
        bgr = load_bgr(item["path"])
        if bgr is not None:
            ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        ax.set_title(
            f"真实: {CLASS_CN[item['true']]}\n预测: {CLASS_CN[item['pred']]} ({item['confidence']:.2f})",
            fontsize=8, color="#b3261e")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def update_thresholds(model_key: str, entry: dict, path: str | Path | None = None) -> Path:
    """把某个模型的置信度阈值写入 models/thresholds.json（原子合并）。"""
    path = Path(path) if path is not None else MODELS_DIR / "thresholds.json"
    data = load_json(path) if path.exists() else {}
    data[model_key] = entry
    tmp = path.with_suffix(".tmp")
    ensure_dir(path.parent)
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)
    return path


def configure_matplotlib_font() -> None:
    """尽量使用 Windows 自带中文字体，避免图表中文乱码。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
