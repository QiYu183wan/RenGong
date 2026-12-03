# -*- coding: utf-8 -*-
"""MobileNetV2 迁移学习训练脚本。

流程：
    1. 使用 ImageNet 预训练 MobileNetV2（不加载顶层分类器）；
    2. 阶段一：冻结主干，只训练分类头；
    3. 阶段二（可选）：解冻末尾若干层，用小学习率微调；
    4. 在 test_clean 与 test_hard 上分别评估，输出 Accuracy、宏平均指标、
       混淆矩阵、Top-1/Top-3、训练曲线、耗时与误分类案例。

注意：
    输入预处理必须使用 keras.applications.mobilenet_v2.preprocess_input，
    不能把 [0,1] 归一化直接套在 ImageNet 预训练权重上。
    数据增强只作用于训练集，验证集和测试集不做随机增强。
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import utils  # noqa: E402

CLASS_NAMES = utils.CLASS_NAMES


def get_tf():
    try:
        import tensorflow as tf
        return tf
    except Exception as exc:  # pragma: no cover - 依赖缺失时的提示
        print("[错误] 无法导入 TensorFlow:", exc)
        print("       请先执行: python -m pip install -r requirements.txt")
        print("       Windows 原生环境目前只能使用 TensorFlow CPU 版；GPU 训练请使用 WSL2。")
        raise SystemExit(1)


def validate_dataset(dataset_dir: Path) -> None:
    for split in ("train", "val", "test_clean", "test_hard"):
        split_dir = dataset_dir / split
        if not split_dir.exists():
            raise SystemExit(f"[错误] 缺少数据目录: {split_dir}，请先运行 generate_dataset.py")
        for cls in CLASS_NAMES:
            cls_dir = split_dir / cls
            files = list(cls_dir.glob("*.png")) if cls_dir.exists() else []
            if not files:
                raise SystemExit(f"[错误] {split}/{cls} 不存在或没有图片")


def count_split(dataset_dir: Path, split: str) -> dict[str, int]:
    return {cls: len(list((dataset_dir / split / cls).glob("*.png"))) for cls in CLASS_NAMES}


def build_datasets(tf, dataset_dir: Path, img_size: int, batch_size: int, seed: int):
    """构建 train/val/test 数据集；train 做增强，val/test 不做。"""
    autotune = tf.data.AUTOTUNE

    def raw(split: str, shuffle: bool):
        ds = tf.keras.utils.image_dataset_from_directory(
            dataset_dir / split,
            labels="inferred",
            label_mode="categorical",
            class_names=CLASS_NAMES,
            image_size=(img_size, img_size),
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            interpolation="bilinear",
        )
        if list(ds.class_names) != CLASS_NAMES:
            raise SystemExit(f"[错误] {split} 的类别顺序与全局定义不一致: {ds.class_names}")
        return ds

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.07),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
    ], name="train_augmentation")

    def preprocess(x, y):
        return tf.keras.applications.mobilenet_v2.preprocess_input(x), y

    def augment(x, y):
        return augmentation(x, training=True), y

    train_ds = raw("train", True).map(augment, num_parallel_calls=autotune) \
        .map(preprocess, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = raw("val", False).map(preprocess, num_parallel_calls=autotune) \
        .cache().prefetch(autotune)
    test_sets = {}
    for split in ("test_clean", "test_hard"):
        test_sets[split] = raw(split, False).map(preprocess, num_parallel_calls=autotune) \
            .cache().prefetch(autotune)
    return train_ds, val_ds, test_sets, augmentation


def make_model(tf, img_size: int, learning_rate: float, weights: str):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights=weights)
    base.trainable = False
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="image")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="prediction")(x)
    model = tf.keras.Model(inputs, outputs, name="mobilenetv2_garbage")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def make_callbacks(tf, models_dir: Path, stage: int, patience: int):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(models_dir / f"mobilenetv2_stage{stage}.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=patience, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=max(1, patience - 1),
            min_lr=1e-6, verbose=1),
    ]


def history_to_rows(history, stage: int, offset: int) -> list[dict]:
    rows = []
    epochs = len(history.history["loss"])
    for i in range(epochs):
        rows.append({
            "stage": stage,
            "epoch": offset + i + 1,
            "loss": float(history.history["loss"][i]),
            "accuracy": float(history.history["accuracy"][i]),
            "val_loss": float(history.history["val_loss"][i]),
            "val_accuracy": float(history.history["val_accuracy"][i]),
            "learning_rate": float(history.history.get("learning_rate", [0.0] * epochs)[i]),
        })
    return rows


def save_history(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    csv_path = output_dir / "cnn_training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    utils.configure_matplotlib_font()

    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=140)
    axes[0].plot(epochs, [r["accuracy"] for r in rows], "o-", label="训练准确率")
    axes[0].plot(epochs, [r["val_accuracy"] for r in rows], "s-", label="验证准确率")
    axes[0].set_title("MobileNetV2 准确率曲线")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [r["loss"] for r in rows], "o-", label="训练损失")
    axes[1].plot(epochs, [r["val_loss"] for r in rows], "s-", label="验证损失")
    axes[1].set_title("MobileNetV2 损失曲线")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    # 标出微调阶段起点
    stage2 = [r["epoch"] for r in rows if r["stage"] == 2]
    if stage2:
        for ax in axes:
            ax.axvline(stage2[0] - 0.5, color="gray", linestyle="--", alpha=0.7)
    fig.tight_layout()
    png_path = output_dir / "cnn_training_curves.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return csv_path, png_path


def collect_paths(dataset_dir: Path, split: str) -> list[Path]:
    """与 image_dataset_from_directory(shuffle=False) 相同的顺序：按类别、文件名排序。"""
    paths: list[Path] = []
    for cls in CLASS_NAMES:
        paths.extend(sorted((dataset_dir / split / cls).glob("*.png")))
    return paths


def evaluate_split(tf, model, ds, y_true_onehot: np.ndarray, paths: list[Path],
                   split_name: str, display_name: str, output_dir: Path) -> dict:
    """测试集评估：Top-1/Top-3、宏平均指标、混淆矩阵、预测明细、错误案例、耗时。"""
    from sklearn.metrics import confusion_matrix

    # 预热
    sample_batch = next(iter(ds))[0][:4]
    _ = model(sample_batch, training=False)

    t0 = time.perf_counter()
    probs = model.predict(ds, verbose=0)
    infer_sec = time.perf_counter() - t0
    # y_true_onehot 兼容传入 one-hot 矩阵或已转换的整数标签
    y_true = (np.argmax(y_true_onehot, axis=1)
              if y_true_onehot.ndim == 2 else y_true_onehot.astype(np.int64))
    preds = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(preds)), preds]

    metrics = utils.macro_metrics(y_true, preds, n_classes=len(CLASS_NAMES))
    metrics["inference_total_sec"] = float(infer_sec)
    metrics["inference_ms_per_image"] = float(infer_sec * 1000.0 / max(1, len(y_true)))
    metrics["top1_accuracy"] = float(metrics["accuracy"])
    metrics["top3_accuracy"] = utils.top_k_accuracy(probs, y_true, k=3)

    cm = confusion_matrix(y_true, preds, labels=list(range(len(CLASS_NAMES))))
    utils.plot_confusion_matrix(
        cm, output_dir / f"confusion_mobilenetv2_{split_name}.png",
        f"{display_name} - {split_name} 混淆矩阵", utils.CLASS_CN)

    with (output_dir / f"confusion_mobilenetv2_{split_name}.csv").open(
            "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + CLASS_NAMES)
        for i, row in enumerate(cm):
            writer.writerow([CLASS_NAMES[i]] + row.tolist())

    wrong_items = []
    with (output_dir / f"predictions_mobilenetv2_{split_name}.csv").open(
            "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true_label", "true_cn", "pred_label", "pred_cn",
                         "confidence", "correct", "top3_hit"] +
                        [f"prob_{c}" for c in CLASS_NAMES])
        for i, (p, yt, yp) in enumerate(zip(paths, y_true, preds)):
            true_name = CLASS_NAMES[int(yt)]
            pred_name = CLASS_NAMES[int(yp)]
            top3 = np.argsort(-probs[i])[:3]
            writer.writerow([str(p), true_name, utils.CLASS_CN[true_name],
                             pred_name, utils.CLASS_CN[pred_name],
                             f"{conf[i]:.6f}", int(yt == yp), int(yt in top3)] +
                            [f"{v:.6f}" for v in probs[i]])
            if yt != yp:
                wrong_items.append({
                    "path": str(p), "true": true_name, "pred": pred_name,
                    "confidence": float(conf[i]),
                })

    utils.plot_misclassified(
        wrong_items, output_dir / f"misclassified_mobilenetv2_{split_name}.png",
        f"{display_name} - {split_name} 误分类案例（共 {len(wrong_items)} 张）")
    metrics["n_errors"] = len(wrong_items)
    return metrics


def threshold_from_val(model, val_ds, y_val: np.ndarray) -> dict:
    probs = model.predict(val_ds, verbose=0)
    preds = np.argmax(probs, axis=1)
    conf = probs[np.arange(len(preds)), preds]
    correct_conf = conf[preds == y_val]
    threshold = float(np.percentile(correct_conf, 10)) if correct_conf.size else 0.60
    threshold = float(np.clip(threshold, 0.40, 0.90))
    accepted = conf >= threshold
    return {
        "threshold": threshold,
        "rule": "验证集正确预测置信度的第10百分位，截断到[0.40, 0.90]",
        "val_coverage": float(np.mean(accepted)),
        "val_accuracy_accepted": float(np.mean(preds[accepted] == y_val[accepted])) if accepted.any() else 0.0,
        "val_samples": int(len(y_val)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="MobileNetV2 迁移学习训练")
    parser.add_argument("--dataset", type=str, default=str(utils.DATASET_DIR))
    parser.add_argument("--models", type=str, default=str(utils.MODELS_DIR))
    parser.add_argument("--output", type=str, default=str(utils.OUTPUT_DIR))
    parser.add_argument("--img-size", type=int, default=160, help="CNN 输入边长，默认 160")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=8, help="冻结主干阶段轮数")
    parser.add_argument("--stage2-epochs", type=int, default=4, help="微调阶段轮数")
    parser.add_argument("--unfreeze-layers", type=int, default=30, help="微调时解冻末尾层数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=str, default="imagenet", choices=["imagenet", "none"],
                        help="默认 imagenet；none 仅用于无网络调试，结果不代表迁移学习效果")
    parser.add_argument("--no-finetune", action="store_true", help="只训练分类头，不做第二阶段微调")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf = get_tf()
    utils.set_global_seed(args.seed)
    tf.get_logger().setLevel("ERROR")

    dataset_dir = Path(args.dataset).resolve()
    models_dir = utils.ensure_dir(Path(args.models).resolve())
    output_dir = utils.ensure_dir(Path(args.output).resolve())
    validate_dataset(dataset_dir)

    print("=" * 60)
    print(f"[环境] TensorFlow {tf.__version__}")
    print(f"[设备] GPU={[d.name for d in tf.config.list_physical_devices('GPU')]} (空表示使用 CPU)")
    print(f"[配置] img_size={args.img_size}, batch={args.batch_size}, seed={args.seed}, "
          f"weights={args.weights}")

    # 类别顺序落盘，供 app 与 compare 校验
    utils.save_json({"class_names": CLASS_NAMES, "class_cn": utils.CLASS_CN},
                    models_dir / "class_names.json")

    train_ds, val_ds, test_sets, _ = build_datasets(
        tf, dataset_dir, args.img_size, args.batch_size, args.seed)

    # 用于阈值与评估的真实标签
    y_val = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in val_ds])
    y_tests, test_paths = {}, {}
    for split, ds in test_sets.items():
        y_tests[split] = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in ds])
        test_paths[split] = collect_paths(dataset_dir, split)

    if args.weights == "imagenet":
        print("[提示] 首次运行会下载 ImageNet 预训练权重，请保持网络可用。")
    else:
        print("[警告] 使用随机初始化权重，结果不属于迁移学习，仅供调试。")

    try:
        model, base = make_model(tf, args.img_size, learning_rate=1e-3, weights=args.weights)
    except Exception as exc:
        print("[错误] 构建 MobileNetV2 失败:", exc)
        print("       常见原因：无法下载 ImageNet 权重或 TensorFlow/Keras 版本不匹配。")
        raise SystemExit(1)

    total_train_sec = 0.0
    all_rows: list[dict] = []

    print("\n[阶段一] 冻结主干，训练分类头")
    t0 = time.perf_counter()
    hist1 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.stage1_epochs,
        callbacks=make_callbacks(tf, models_dir, stage=1, patience=3),
        shuffle=False, verbose=2)
    stage1_sec = time.perf_counter() - t0
    total_train_sec += stage1_sec
    all_rows += history_to_rows(hist1, stage=1, offset=0)
    print(f"[阶段一] 完成，用时 {stage1_sec:.1f}s")

    if not args.no_finetune:
        print(f"\n[阶段二] 解冻末尾 {args.unfreeze_layers} 层进行微调（BN 层保持冻结）")
        # 从阶段一最优权重继续
        best_stage1 = models_dir / "mobilenetv2_stage1.keras"
        if best_stage1.exists():
            model.load_weights(best_stage1)
        base.trainable = True
        for layer in base.layers[:-args.unfreeze_layers]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        t0 = time.perf_counter()
        hist2 = model.fit(
            train_ds, validation_data=val_ds, epochs=args.stage2_epochs,
            callbacks=make_callbacks(tf, models_dir, stage=2, patience=2),
            shuffle=False, verbose=2)
        stage2_sec = time.perf_counter() - t0
        total_train_sec += stage2_sec
        all_rows += history_to_rows(hist2, stage=2, offset=len(all_rows))
        print(f"[阶段二] 完成，用时 {stage2_sec:.1f}s")

    # 保存最终模型（优先使用阶段二最优检查点）
    final_ckpt = models_dir / "mobilenetv2_stage2.keras"
    if not final_ckpt.exists():
        final_ckpt = models_dir / "mobilenetv2_stage1.keras"
    model_path = models_dir / "mobilenetv2.keras"
    if final_ckpt.exists():
        import shutil
        shutil.copyfile(final_ckpt, model_path)
    else:
        model.save(model_path)
    print(f"[保存] 模型 {model_path}")

    history_csv, curves_png = save_history(all_rows, output_dir)

    val_probs = model.predict(val_ds, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_metrics = utils.macro_metrics(y_val, val_pred)
    threshold_info = threshold_from_val(model, val_ds, y_val)

    display = "MobileNetV2 迁移学习"
    test_metrics = {}
    for split, ds in test_sets.items():
        print(f"[评估] {display} on {split}")
        m = evaluate_split(tf, model, ds, y_tests[split], test_paths[split],
                           split, display, output_dir)
        test_metrics[split] = m
        print(f"        Top1={m['top1_accuracy']:.4f}, Top3={m['top3_accuracy']:.4f}, "
              f"MacroF1={m['macro_f1']:.4f}, 推理={m['inference_ms_per_image']:.2f} ms/张")

    result = {
        "model": "mobilenetv2",
        "display_name": display,
        "model_type": "deep_learning",
        "class_names": CLASS_NAMES,
        "class_cn": utils.CLASS_CN,
        "feature_version": None,
        "feature_config": None,
        "input_size": args.img_size,
        "backbone": "MobileNetV2",
        "pretrained_weights": args.weights,
        "preprocess": "keras.applications.mobilenet_v2.preprocess_input",
        "augmentation": "RandomFlip/RandomRotation/RandomZoom/RandomContrast（仅训练集）",
        "finetuned": not args.no_finetune,
        "unfreeze_layers": 0 if args.no_finetune else args.unfreeze_layers,
        "stage1_epochs_run": len(hist1.history["loss"]),
        "stage2_epochs_run": len(all_rows) - len(hist1.history["loss"]),
        "train_time_sec": total_train_sec,
        "n_train": int(sum(count_split(dataset_dir, "train").values())),
        "n_val": int(len(y_val)),
        "seed": args.seed,
        "val_metrics": val_metrics,
        "threshold": threshold_info,
        "test_sets": test_metrics,
        "dataset_counts": {s: count_split(dataset_dir, s)
                           for s in ("train", "val", "test_clean", "test_hard")},
        "history_csv": history_csv.name,
        "curves_png": curves_png.name,
        "test_clean_top3_accuracy": test_metrics["test_clean"]["top3_accuracy"],
        "test_hard_top3_accuracy": test_metrics["test_hard"]["top3_accuracy"],
        "environment": utils.environment_info(),
    }
    utils.save_json(result, output_dir / "metrics_mobilenetv2.json")
    utils.save_json({
        "model": "mobilenetv2",
        "display_name": display,
        "class_names": CLASS_NAMES,
        "input_size": args.img_size,
        "preprocess": "keras.applications.mobilenet_v2.preprocess_input",
        "threshold": threshold_info["threshold"],
        "val_metrics": val_metrics,
        "pretrained_weights": args.weights,
    }, models_dir / "mobilenetv2_meta.json")
    utils.update_thresholds("mobilenetv2", {
        "threshold": threshold_info["threshold"],
        "rule": threshold_info["rule"],
        "val_accuracy_accepted": threshold_info["val_accuracy_accepted"],
    })

    # 清理阶段检查点，只保留最终模型
    for tmp in (models_dir / "mobilenetv2_stage1.keras", models_dir / "mobilenetv2_stage2.keras"):
        if tmp.exists():
            tmp.unlink()

    print(f"[保存] 指标 {output_dir / 'metrics_mobilenetv2.json'}")
    print(f"[保存] 训练曲线 {curves_png}")
    print("\n[完成] MobileNetV2 迁移学习训练与评估结束。")


if __name__ == "__main__":
    main()
