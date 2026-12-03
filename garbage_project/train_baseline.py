# -*- coding: utf-8 -*-
"""训练传统机器学习基线：SVM(RBF) 与随机森林。

两者共用同一份手工特征（HSV 颜色直方图 + 简化 HOG），
同一套类别顺序、训练集、验证集和测试集。

调参只使用验证集；test_clean / test_hard 仅用于最终评估。
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import features
import utils

MODEL_KEY = {"SVM": "svm", "RandomForest": "random_forest"}


def collect_split(dataset_dir: Path, split: str) -> tuple[list[Path], np.ndarray, dict[str, int]]:
    """按固定类别顺序收集一个 split 的图片路径与标签。"""
    split_dir = dataset_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"找不到数据目录: {split_dir}，请先运行 generate_dataset.py")
    paths: list[Path] = []
    labels: list[int] = []
    counts: dict[str, int] = {}
    for idx, cls in enumerate(features.CLASS_NAMES):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"缺少类别目录: {cls_dir}")
        files = sorted(cls_dir.glob("*.png"))
        if not files:
            raise FileNotFoundError(f"类别目录中没有图片: {cls_dir}")
        counts[cls] = len(files)
        paths.extend(files)
        labels.extend([idx] * len(files))
    return paths, np.asarray(labels, dtype=np.int64), counts


def load_split_features(dataset_dir: Path, split: str, cache_dir: Path,
                        verbose: bool = True) -> tuple[np.ndarray, np.ndarray, list[Path], dict[str, int]]:
    """提取特征并剔除无法读取的样本。"""
    paths, labels, counts = collect_split(dataset_dir, split)
    cache_file = cache_dir / f"features_{split}_{features.FEATURE_VERSION}.npz"
    X, valid, bad = features.extract_features(paths, cache_path=cache_file, verbose=verbose)
    if not valid.all():
        print(f"[警告] {split}: {len(bad)} 张图片无法读取，已从训练/评估中剔除")
    paths = [p for p, ok in zip(paths, valid) if ok]
    return X[valid], labels[valid], paths, counts


def make_splits(dataset_dir: Path, cache_dir: Path) -> dict:
    data = {}
    for split in ("train", "val", "test_clean", "test_hard"):
        print(f"\n[加载] {split}")
        X, y, paths, counts = load_split_features(dataset_dir, split, cache_dir)
        data[split] = {"X": X, "y": y, "paths": paths, "counts": counts}
        print(f"[加载] {split}: X={X.shape}, 类别计数={counts}")
    return data


def measure_feature_time(paths: list[Path], limit: int = 40) -> float:
    """测量单张图片“读取 + 特征提取”的平均耗时（毫秒）。"""
    sample = paths[:limit]
    if not sample:
        return 0.0
    start = time.perf_counter()
    for p in sample:
        features.extract_features_from_path(p)
    return (time.perf_counter() - start) * 1000.0 / len(sample)


def evaluate(model, scaler, split_name: str, X: np.ndarray, y: np.ndarray,
             paths: list[Path], model_key: str, display_name: str,
             output_dir: Path, class_cn: dict[str, str]) -> dict:
    """在指定测试集上评估并保存指标、混淆矩阵、预测明细与错误案例。"""
    Xs = scaler.transform(X)
    # 预热，避免首次调用的额外开销影响计时
    if len(Xs) > 8:
        model.predict_proba(Xs[:8])
    t0 = time.perf_counter()
    probs = model.predict_proba(Xs)
    infer_sec = time.perf_counter() - t0
    preds = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(preds)), preds]

    metrics = utils.macro_metrics(y, preds, n_classes=len(features.CLASS_NAMES))
    metrics["inference_total_sec"] = float(infer_sec)
    metrics["inference_ms_per_image"] = float(infer_sec * 1000.0 / max(1, len(y)))
    metrics["top1_accuracy"] = float(metrics["accuracy"])

    cm = confusion_matrix(y, preds, labels=list(range(len(features.CLASS_NAMES))))
    utils.plot_confusion_matrix(
        cm, output_dir / f"confusion_{model_key}_{split_name}.png",
        f"{display_name} - {split_name} 混淆矩阵", class_cn)

    # 保存混淆矩阵 CSV
    with (output_dir / f"confusion_{model_key}_{split_name}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + features.CLASS_NAMES)
        for i, row in enumerate(cm):
            writer.writerow([features.CLASS_NAMES[i]] + row.tolist())

    # 保存预测明细
    pred_path = output_dir / f"predictions_{model_key}_{split_name}.csv"
    with pred_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_label", "true_cn", "pred_label", "pred_cn",
                         "confidence", "correct"] + [f"prob_{c}" for c in features.CLASS_NAMES])
        wrong_items = []
        for i, (p, yt, yp) in enumerate(zip(paths, y, preds)):
            true_name = features.CLASS_NAMES[int(yt)]
            pred_name = features.CLASS_NAMES[int(yp)]
            writer.writerow([str(p), true_name, class_cn[true_name], pred_name, class_cn[pred_name],
                             f"{conf[i]:.6f}", int(yt == yp)] + [f"{v:.6f}" for v in probs[i]])
            if yt != yp:
                wrong_items.append({
                    "path": str(p), "true": true_name, "pred": pred_name,
                    "confidence": float(conf[i]),
                })

    utils.plot_misclassified(
        wrong_items, output_dir / f"misclassified_{model_key}_{split_name}.png",
        f"{display_name} - {split_name} 误分类案例（共 {len(wrong_items)} 张）")
    metrics["n_errors"] = len(wrong_items)
    metrics["prediction_csv"] = pred_path.name
    metrics["confusion_png"] = f"confusion_{model_key}_{split_name}.png"
    return metrics


def validation_threshold(probs: np.ndarray, y: np.ndarray) -> dict:
    """在验证集上选择置信度阈值。

    规则：取验证集中预测正确样本置信度的第 10 百分位，并截断到 [0.40, 0.90]。
    该阈值只依赖验证集，不使用测试集。
    """
    preds = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(preds)), preds]
    correct_conf = conf[preds == y]
    if correct_conf.size == 0:
        threshold = 0.60
    else:
        threshold = float(np.percentile(correct_conf, 10))
    threshold = float(np.clip(threshold, 0.40, 0.90))
    accepted = conf >= threshold
    return {
        "threshold": threshold,
        "rule": "验证集正确预测置信度的第10百分位，截断到[0.40, 0.90]",
        "val_coverage": float(np.mean(accepted)),
        "val_accuracy_accepted": float(np.mean(preds[accepted] == y[accepted])) if accepted.any() else 0.0,
        "val_samples": int(len(y)),
    }


def search_and_train(name: str, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray, seed: int,
                     output_dir: Path) -> tuple[object, dict, float, list[dict]]:
    """在验证集上网格搜索，返回最优模型、参数、训练耗时与搜索记录。"""
    if name == "SVM":
        param_grid = [{"C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 0.01)]
        estimator_cls = SVC
    else:
        param_grid = [{"n_estimators": n, "max_depth": d} for n in (200, 400) for d in (None, 20)]
        estimator_cls = RandomForestClassifier

    def build_model(params: dict):
        if name == "SVM":
            # scikit-learn 1.9 起 SVC(probability=True) 已弃用，改用校准包装获得概率输出
            svc = SVC(kernel="rbf", random_state=seed, cache_size=1000, **params)
            return CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)

    records = []
    best_model, best_params, best_score = None, None, (-1.0, -1.0)
    search_start = time.perf_counter()
    for idx, params in enumerate(param_grid, 1):
        model = build_model(params)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0
        val_pred = model.predict(X_val)
        m = utils.macro_metrics(y_val, val_pred, n_classes=len(features.CLASS_NAMES))
        score = (m["macro_f1"], m["accuracy"])
        records.append({
            "model": name, "params": str(params), "val_macro_f1": m["macro_f1"],
            "val_accuracy": m["accuracy"], "fit_sec": fit_sec,
        })
        print(f"[搜索] {name} {params} -> val_F1={m['macro_f1']:.4f}, "
              f"val_Acc={m['accuracy']:.4f}, 用时 {fit_sec:.1f}s")
        if score > best_score:
            best_score, best_model, best_params = score, model, params
    search_sec = time.perf_counter() - search_start

    with (output_dir / f"search_{MODEL_KEY[name]}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    return best_model, best_params, search_sec, records


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 SVM 与随机森林基线")
    parser.add_argument("--dataset", type=str, default=str(utils.DATASET_DIR))
    parser.add_argument("--models", type=str, default=str(utils.MODELS_DIR))
    parser.add_argument("--output", type=str, default=str(utils.OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", type=str, default="svm,rf",
                        help="只训练指定模型，可选 svm,rf，默认两者都训练")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset).resolve()
    models_dir = utils.ensure_dir(Path(args.models).resolve())
    output_dir = utils.ensure_dir(Path(args.output).resolve())
    cache_dir = utils.ensure_dir(output_dir / "cache")
    utils.set_global_seed(args.seed)

    print("=" * 60)
    print("[环境] " + str(utils.environment_info()["packages"]))
    print(f"[配置] seed={args.seed}, 特征={features.FEATURE_VERSION}")

    splits = make_splits(dataset_dir, cache_dir)
    # 所有 split 的类别顺序由 features.CLASS_NAMES 固定，这里再校验一遍
    if len(features.CLASS_NAMES) != 4:
        raise ValueError("类别数量必须为 4")

    # 保存类别顺序，供其他脚本和 app 校验
    utils.save_json({"class_names": features.CLASS_NAMES, "class_cn": features.CLASS_CN},
                    models_dir / "class_names.json")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(splits["train"]["X"])
    X_val = scaler.transform(splits["val"]["X"])
    joblib.dump({
        "scaler": scaler,
        "feature_version": features.FEATURE_VERSION,
        "feature_config": features.feature_config(),
        "class_names": features.CLASS_NAMES,
    }, models_dir / "scaler.joblib")
    print(f"\n[预处理] StandardScaler 已保存，特征维度={X_train.shape[1]}")

    feature_ms = measure_feature_time(splits["test_clean"]["paths"])
    print(f"[计时] 单张图片读取+特征提取平均 {feature_ms:.1f} ms")

    to_train = [n for n, key in (("SVM", "svm"), ("RandomForest", "rf")) if key in args.only.lower()]
    targets = {"SVM": models_dir / "svm.joblib", "RandomForest": models_dir / "random_forest.joblib"}

    for name in to_train:
        print("\n" + "=" * 60)
        print(f"[训练] {name}")
        model, best_params, search_sec, _ = search_and_train(
            name, X_train, splits["train"]["y"], X_val, splits["val"]["y"], args.seed, output_dir)
        # 记录最优模型在训练集上的实际拟合耗时（重新计时一次，便于报告引用）
        t0 = time.perf_counter()
        model.fit(X_train, splits["train"]["y"])
        train_sec = time.perf_counter() - t0
        print(f"[训练] {name} 最优参数={best_params}, 拟合耗时={train_sec:.1f}s, "
              f"网格搜索总耗时={search_sec:.1f}s")

        model_path = targets[name]
        joblib.dump(model, model_path)

        val_probs = model.predict_proba(X_val)
        val_pred = np.argmax(val_probs, axis=1)
        val_metrics = utils.macro_metrics(splits["val"]["y"], val_pred)
        threshold_info = validation_threshold(val_probs, splits["val"]["y"])

        display = "SVM (RBF)" if name == "SVM" else "随机森林"
        model_key = MODEL_KEY[name]

        test_metrics = {}
        for split in ("test_clean", "test_hard"):
            print(f"[评估] {name} on {split}")
            test_metrics[split] = evaluate(
                model, scaler, split,
                splits[split]["X"], splits[split]["y"], splits[split]["paths"],
                model_key, display, output_dir, features.CLASS_CN)
            m = test_metrics[split]
            print(f"        Acc={m['accuracy']:.4f}, MacroF1={m['macro_f1']:.4f}, "
                  f"MacroP={m['macro_precision']:.4f}, MacroR={m['macro_recall']:.4f}, "
                  f"推理={m['inference_ms_per_image']:.2f} ms/张")

        result = {
            "model": model_key,
            "display_name": display,
            "model_type": "traditional",
            "class_names": features.CLASS_NAMES,
            "class_cn": features.CLASS_CN,
            "feature_version": features.FEATURE_VERSION,
            "feature_config": features.feature_config(),
            "feature_extract_ms_per_image": feature_ms,
            "best_params": best_params,
            "search_time_sec": search_sec,
            "train_time_sec": train_sec,
            "n_train": int(len(splits["train"]["y"])),
            "n_val": int(len(splits["val"]["y"])),
            "seed": args.seed,
            "val_metrics": val_metrics,
            "threshold": threshold_info,
            "test_sets": test_metrics,
            "dataset_counts": {s: splits[s]["counts"] for s in splits},
            "environment": utils.environment_info(),
        }
        utils.save_json(result, output_dir / f"metrics_{model_key}.json")

        meta = {
            "model": model_key,
            "display_name": display,
            "class_names": features.CLASS_NAMES,
            "feature_version": features.FEATURE_VERSION,
            "feature_config": features.feature_config(),
            "best_params": best_params,
            "threshold": threshold_info["threshold"],
            "val_metrics": val_metrics,
        }
        utils.save_json(meta, models_dir / f"{model_key}_meta.json")
        utils.update_thresholds(model_key, {
            "threshold": threshold_info["threshold"],
            "rule": threshold_info["rule"],
            "val_accuracy_accepted": threshold_info["val_accuracy_accepted"],
        })
        print(f"[保存] 模型 {model_path}")
        print(f"[保存] 指标 {output_dir / f'metrics_{model_key}.json'}")
        print(f"[阈值] {model_key}: {threshold_info['threshold']:.3f}")

    print("\n[完成] 基线模型训练与评估结束。")


if __name__ == "__main__":
    main()
