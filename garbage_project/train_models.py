# -*- coding: utf-8 -*-
"""训练两种传统机器学习模型：SVM 与随机森林，并输出评价指标。

流程：
    1. 从 dataset/train 读取训练图片并提取手工特征；
    2. 只用训练集拟合 StandardScaler，验证集和测试集只做变换；
    3. 分别训练 SVM 与随机森林；
    4. 在 val / test_clean / test_hard 上计算 Accuracy、宏平均 F1 与混淆矩阵；
    5. 保存模型、指标 CSV/JSON 和混淆矩阵图片。

两个模型使用完全相同的特征、训练集和测试集，便于公平比较。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

import features  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
ALL_SPLITS = ("train", "val", "test_clean", "test_hard")
EVAL_SPLITS = ("test_clean", "test_hard")


def configure_plot_font() -> None:
    """尽量使用系统中文字体，避免图表中的中文显示为方块。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def collect_split(dataset_dir: Path, split: str) -> tuple[list[Path], np.ndarray, dict[str, int]]:
    """按固定类别顺序收集一个 split 的图片路径和标签。"""
    split_dir = dataset_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"找不到数据目录：{split_dir}\n请先运行：python generate_dataset.py --seed 42")

    paths: list[Path] = []
    labels: list[int] = []
    counts: dict[str, int] = {}

    for label, cls in enumerate(features.CLASS_NAMES):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(
                f"缺少类别目录：{cls_dir}\n目录结构应为 dataset/{split}/<类别>/，请重新生成数据。")
        files = sorted(cls_dir.glob("*.png"))
        if not files:
            raise FileNotFoundError(
                f"类别目录中没有 PNG 图片：{cls_dir}\n请重新运行 generate_dataset.py。")
        counts[cls] = len(files)
        paths.extend(files)
        labels.extend([label] * len(files))

    return paths, np.asarray(labels, dtype=np.int64), counts


def load_split_features(dataset_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """读取一个 split 的所有图片并提取特征，跳过无法读取的图片。"""
    paths, labels, counts = collect_split(dataset_dir, split)
    X = np.zeros((len(paths), features.FEATURE_DIM), dtype=np.float32)
    valid = np.zeros(len(paths), dtype=bool)
    bad_paths: list[str] = []

    for i, path in enumerate(paths):
        feat = features.extract_features_from_path(path)
        if feat is None:
            bad_paths.append(str(path))
            continue
        X[i] = feat
        valid[i] = True

    if bad_paths:
        print(f"[警告] {split}: {len(bad_paths)} 张图片无法读取，已跳过：")
        for p in bad_paths[:5]:
            print(f"        {p}")
        if len(bad_paths) > 5:
            print(f"        …… 其余 {len(bad_paths) - 5} 张省略")

    if not valid.any():
        raise RuntimeError(f"{split} 中没有任何图片读取成功，请检查数据是否损坏。")

    return X[valid], labels[valid], counts


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算 Accuracy 与宏平均 Precision / Recall / F1，以及各类别指标。"""
    labels = list(range(len(features.CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "n_samples": int(len(y_true)),
        "per_class": {
            cls: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, cls in enumerate(features.CLASS_NAMES)
        },
    }


def save_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    """绘制并保存带数值标注的混淆矩阵图片。"""
    configure_plot_font()
    labels = [f"{i}\n{features.CLASS_CN[c]}" for i, c in enumerate(features.CLASS_NAMES)]
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=130)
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_models(seed: int) -> dict[str, tuple[str, object]]:
    """构造两个使用固定参数的模型，不进行网格搜索。"""
    svm = CalibratedClassifierCV(
        SVC(kernel="rbf", C=10, gamma="scale", random_state=seed),
        method="sigmoid", cv=3, ensemble=False,
    )
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    return {
        "svm": ("SVM", svm),
        "random_forest": ("随机森林", rf),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 SVM 与随机森林并评估")
    parser.add_argument("--dataset", type=str, default=str(BASE_DIR / "dataset"))
    parser.add_argument("--models", type=str, default=str(BASE_DIR / "models"))
    parser.add_argument("--output", type=str, default=str(BASE_DIR / "output"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_dir = Path(args.dataset).resolve()
    models_dir = Path(args.models).resolve()
    output_dir = Path(args.output).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print(f"数据集目录：{dataset_dir}")
    print(f"模型目录  ：{models_dir}")
    print(f"输出目录  ：{output_dir}")
    print(f"随机种子  ：{args.seed}")
    print(f"特征维度  ：{features.FEATURE_DIM}（HSV 32 + 简化 HOG 1764）")
    print("=" * 64)

    # 1. 读取并提取特征
    data: dict[str, dict] = {}
    for split in ALL_SPLITS:
        print(f"\n[加载] {split}")
        X, y, counts = load_split_features(dataset_dir, split)
        data[split] = {"X": X, "y": y, "counts": counts}
        print(f"[加载] {split}: 特征 {X.shape}，各类别 {counts}")

    # 2. 标准化：只在训练集上 fit，避免测试数据泄漏
    scaler = StandardScaler()
    X_train = scaler.fit_transform(data["train"]["X"])
    y_train = data["train"]["y"]
    X_eval = {split: scaler.transform(data[split]["X"]) for split in EVAL_SPLITS}
    print(f"\n[预处理] StandardScaler 只在训练集上拟合，特征维度={X_train.shape[1]}")

    joblib.dump(scaler, models_dir / "scaler.joblib")
    with (models_dir / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump({"class_names": features.CLASS_NAMES, "class_cn": features.CLASS_CN},
                  f, ensure_ascii=False, indent=2)

    # 3. 训练并评估
    rows: list[dict] = []
    for model_key, (display_name, model) in build_models(args.seed).items():
        print("\n" + "=" * 64)
        print(f"[训练] {display_name}")

        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - start
        print(f"[训练] 完成，耗时 {train_sec:.2f} 秒")

        joblib.dump(model, models_dir / f"{model_key}.joblib")

        model_report = {
            "model": model_key,
            "display_name": display_name,
            "class_names": features.CLASS_NAMES,
            "class_cn": features.CLASS_CN,
            "feature_dim": features.FEATURE_DIM,
            "n_train": int(len(y_train)),
            "train_time_sec": round(train_sec, 4),
            "seed": args.seed,
            "dataset_counts": {s: data[s]["counts"] for s in ALL_SPLITS},
            "test_sets": {},
        }

        for split in EVAL_SPLITS:
            Xs = X_eval[split]
            y_true = data[split]["y"]
            y_pred = np.argmax(model.predict_proba(Xs), axis=1)

            metrics = compute_metrics(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(features.CLASS_NAMES))))

            png_path = output_dir / f"confusion_{model_key}_{split}.png"
            save_confusion_matrix(
                cm, png_path,
                f"{display_name} - {split} 混淆矩阵（Accuracy={metrics['accuracy']:.4f}）",
            )

            cm_csv_path = output_dir / f"confusion_{model_key}_{split}.csv"
            with cm_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["真实\\预测"] + features.CLASS_NAMES)
                for i, row_values in enumerate(cm):
                    writer.writerow([features.CLASS_NAMES[i]] + row_values.tolist())

            model_report["test_sets"][split] = {
                **metrics,
                "confusion_matrix": cm.tolist(),
                "confusion_png": png_path.name,
            }

            rows.append({
                "model": model_key,
                "model_name": display_name,
                "test_set": split,
                "n_samples": metrics["n_samples"],
                "accuracy": round(metrics["accuracy"], 4),
                "macro_precision": round(metrics["macro_precision"], 4),
                "macro_recall": round(metrics["macro_recall"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "train_time_sec": round(train_sec, 2),
            })

            print(f"[评估] {split}: Accuracy={metrics['accuracy']:.4f}, "
                  f"Macro-F1={metrics['macro_f1']:.4f}, "
                  f"Macro-P={metrics['macro_precision']:.4f}, "
                  f"Macro-R={metrics['macro_recall']:.4f}")

        with (output_dir / f"metrics_{model_key}.json").open("w", encoding="utf-8") as f:
            json.dump(model_report, f, ensure_ascii=False, indent=2)

        print(f"[保存] 模型 -> {models_dir / f'{model_key}.joblib'}")
        print(f"[保存] 指标 -> {output_dir / f'metrics_{model_key}.json'}")

    # 4. 汇总指标表
    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 64)
    print("[汇总] 指标表：")
    header = f"{'模型':<12}{'测试集':<12}{'Accuracy':<10}{'Macro-F1':<10}{'耗时(s)':<8}"
    print(header)
    for row in rows:
        print(f"{row['model_name']:<12}{row['test_set']:<12}"
              f"{row['accuracy']:<10.4f}{row['macro_f1']:<10.4f}{row['train_time_sec']:<8.2f}")
    print(f"\n[完成] 指标已写入 {csv_path}")
    print("[提醒] 以上图片均为程序生成的虚拟示意图，指标不代表真实垃圾照片上的准确率。")


if __name__ == "__main__":
    main()
