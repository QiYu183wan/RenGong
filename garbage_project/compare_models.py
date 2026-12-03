# -*- coding: utf-8 -*-
"""汇总 SVM / 随机森林 / MobileNetV2 的评估结果，生成统一比较表与比较图。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import utils

MODEL_ORDER = [("svm", "SVM (RBF)"), ("random_forest", "随机森林"),
               ("mobilenetv2", "MobileNetV2 迁移学习")]


def load_results(output_dir: Path) -> dict[str, dict]:
    results = {}
    for key, display in MODEL_ORDER:
        path = output_dir / f"metrics_{key}.json"
        if not path.exists():
            print(f"[跳过] 未找到 {path.name}，请先训练 {display}")
            continue
        data = utils.load_json(path)
        if data.get("class_names") != utils.CLASS_NAMES:
            raise ValueError(f"{path.name} 的类别顺序与全局定义不一致: {data.get('class_names')}")
        results[key] = data
    return results


def build_table(results: dict[str, dict]) -> list[dict]:
    rows = []
    for key, display in MODEL_ORDER:
        if key not in results:
            continue
        data = results[key]
        for split in ("test_clean", "test_hard"):
            m = data.get("test_sets", {}).get(split)
            if not m:
                continue
            rows.append({
                "model": key,
                "model_name": data.get("display_name", display),
                "test_set": split,
                "accuracy": round(float(m["accuracy"]), 4),
                "macro_precision": round(float(m["macro_precision"]), 4),
                "macro_recall": round(float(m["macro_recall"]), 4),
                "macro_f1": round(float(m["macro_f1"]), 4),
                "top3_accuracy": (round(float(m["top3_accuracy"]), 4)
                                  if "top3_accuracy" in m else ""),
                "train_time_sec": round(float(data.get("train_time_sec", 0.0)), 2),
                "inference_ms_per_image": round(float(m.get("inference_ms_per_image", 0.0)), 3),
                "n_samples": int(m.get("n_samples", 0)),
            })
    return rows


def save_table(rows: list[dict], output_dir: Path) -> Path:
    path = output_dir / "comparison_metrics.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def plot_comparison(results: dict[str, dict], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    utils.configure_matplotlib_font()

    present = [k for k, _ in MODEL_ORDER if k in results]
    names = [results[k].get("display_name", k) for k in present]
    splits = ["test_clean", "test_hard"]
    split_cn = {"test_clean": "标准测试集", "test_hard": "复杂背景测试集"}

    def metric_values(metric: str) -> dict[str, list[float]]:
        out = {}
        for split in splits:
            vals = []
            for k in present:
                m = results[k].get("test_sets", {}).get(split, {})
                vals.append(float(m.get(metric, 0.0)))
            out[split] = vals
        return out

    x = np.arange(len(present))
    width = 0.36

    for metric, fname, title, ylim in [
        ("macro_f1", "comparison_macro_f1.png", "三模型 Macro F1 对比", (0, 1.05)),
        ("accuracy", "comparison_accuracy.png", "三模型 Accuracy 对比", (0, 1.05)),
    ]:
        values = metric_values(metric)
        fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=140)
        for i, split in enumerate(splits):
            offset = (i - 0.5) * width
            bars = ax.bar(x + offset, values[split], width, label=split_cn[split])
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, names, fontsize=9)
        ax.set_ylim(*ylim)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / fname, bbox_inches="tight")
        plt.close(fig)

    # 推理耗时（对数坐标，CNN 与手工特征模型量级差异较大）
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=140)
    infer = metric_values("inference_ms_per_image")
    for i, split in enumerate(splits):
        offset = (i - 0.5) * width
        ax.bar(x + offset, infer[split], width, label=split_cn[split])
    ax.set_xticks(x, names, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("单张推理耗时 (ms, 对数坐标)")
    ax.set_title("三模型推理耗时对比")
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_inference_time.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[输出] 比较图已保存到 {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成三模型统一比较表与比较图")
    parser.add_argument("--output", type=str, default=str(utils.OUTPUT_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output).resolve()
    results = load_results(output_dir)
    if not results:
        raise SystemExit("[错误] 没有任何模型结果，请先训练模型。")

    rows = build_table(results)
    if not rows:
        raise SystemExit("[错误] 结果文件结构不完整。")
    path = save_table(rows, output_dir)

    print("\n" + "=" * 90)
    print("统一比较结果（测试集仅用于最终评估，调参仅使用验证集）")
    print("=" * 90)
    header = f"{'模型':<22}{'测试集':<14}{'Acc':>8}{'MacroP':>9}{'MacroR':>9}{'MacroF1':>9}{'Top3':>8}{'训练s':>9}{'推理ms':>9}"
    print(header)
    for r in rows:
        print(f"{r['model_name']:<22}{r['test_set']:<14}{r['accuracy']:>8.4f}"
              f"{r['macro_precision']:>9.4f}{r['macro_recall']:>9.4f}{r['macro_f1']:>9.4f}"
              f"{str(r['top3_accuracy']):>8}{r['train_time_sec']:>9.2f}"
              f"{r['inference_ms_per_image']:>9.3f}")

    plot_comparison(results, output_dir)
    utils.save_json({
        "environment": utils.environment_info(),
        "class_names": utils.CLASS_NAMES,
        "seeds": {k: v.get("seed") for k, v in results.items()},
        "dataset_counts": {k: v.get("dataset_counts") for k, v in results.items()},
        "comparison_csv": "comparison_metrics.csv",
    }, output_dir / "run_environment.json")
    print(f"\n[保存] {path}")
    print(f"[保存] {output_dir / 'run_environment.json'}")


if __name__ == "__main__":
    main()
