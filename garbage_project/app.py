# -*- coding: utf-8 -*-
"""Streamlit 演示界面：上传图片 -> 选择模型 -> 预测类别 / Top-3 / 投放提示。

启动：
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import features
import utils

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

ADVICE = {
    "recyclable": (
        "投放建议：清空内容物并简单清洁，纸箱压扁、瓶罐尽量压扁后投入可回收物桶。\n\n"
        "注意：被油污严重污染的纸张、复合包装材料可能不属于可回收物，请以当地规定为准。"
    ),
    "kitchen": (
        "投放建议：沥干水分并去除塑料包装袋后，投入厨余垃圾（湿垃圾）桶。\n\n"
        "注意：大骨头、贝壳、榴莲壳等在不同城市归类可能不同，请以当地规定为准。"
    ),
    "hazardous": (
        "投放建议：保持物品完整，不要拆解、挤压或刺破，投入有害垃圾桶或社区有害垃圾回收点。\n\n"
        "注意：电池、灯管、过期药品、油漆桶等切勿混入其他垃圾或厨余垃圾。"
    ),
    "other": (
        "投放建议：尽量沥干水分后投入其他垃圾（干垃圾）桶。\n\n"
        "注意：难以判断时请优先查询当地垃圾分类指南，避免误投。"
    ),
}

MODEL_LABELS = {
    "svm": "SVM (RBF)",
    "random_forest": "随机森林",
    "mobilenetv2": "MobileNetV2 迁移学习",
}
MODEL_FILES = {
    "svm": MODELS_DIR / "svm.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
    "mobilenetv2": MODELS_DIR / "mobilenetv2.keras",
}


@st.cache_resource(show_spinner=False)
def load_class_names(path_str: str, _mtime: float) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


@st.cache_resource(show_spinner=False)
def load_joblib(path_str: str, _mtime: float):
    return joblib.load(path_str)


@st.cache_resource(show_spinner=False)
def load_keras(path_str: str, _mtime: float):
    import tensorflow as tf
    return tf.keras.models.load_model(path_str)


def read_meta(model_key: str) -> dict | None:
    path = MODELS_DIR / f"{model_key}_meta.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_threshold(model_key: str, meta: dict) -> float:
    path = MODELS_DIR / "thresholds.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if model_key in data and "threshold" in data[model_key]:
            return float(data[model_key]["threshold"])
    return float(meta.get("threshold", 0.60))


def predict_traditional(model_key: str, rgb: np.ndarray) -> np.ndarray:
    meta = read_meta(model_key)
    if meta is None:
        raise FileNotFoundError(f"缺少模型元数据 {model_key}_meta.json")
    if meta.get("class_names") != features.CLASS_NAMES:
        raise ValueError("模型类别顺序与 features.CLASS_NAMES 不一致，请重新训练模型。")
    if meta.get("feature_version") != features.FEATURE_VERSION:
        raise ValueError(
            f"模型特征版本 {meta.get('feature_version')} 与当前特征版本 "
            f"{features.FEATURE_VERSION} 不一致，请重新训练。")

    scaler_path = MODELS_DIR / "scaler.joblib"
    if not scaler_path.exists():
        raise FileNotFoundError("缺少 models/scaler.joblib，请先运行 train_baseline.py")
    bundle = load_joblib(str(scaler_path), scaler_path.stat().st_mtime)
    scaler = bundle["scaler"] if isinstance(bundle, dict) else bundle
    if isinstance(bundle, dict) and bundle.get("feature_version") != features.FEATURE_VERSION:
        raise ValueError("标准化器与当前特征版本不一致，请重新训练。")

    bgr = rgb[:, :, ::-1].copy()
    feat = features.extract_features_from_bgr(bgr).reshape(1, -1)
    model = load_joblib(str(MODEL_FILES[model_key]), MODEL_FILES[model_key].stat().st_mtime)
    if list(getattr(model, "classes_", [])) != list(range(len(features.CLASS_NAMES))):
        raise ValueError("模型类别索引与全局类别顺序不一致，请重新训练。")
    return model.predict_proba(scaler.transform(feat))[0]


def predict_cnn(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    import time
    import tensorflow as tf

    meta = read_meta("mobilenetv2")
    if meta is None:
        raise FileNotFoundError("缺少 models/mobilenetv2_meta.json")
    if meta.get("class_names") != features.CLASS_NAMES:
        raise ValueError("CNN 模型类别顺序与全局定义不一致，请重新训练。")
    input_size = int(meta.get("input_size", 160))
    model = load_keras(str(MODEL_FILES["mobilenetv2"]), MODEL_FILES["mobilenetv2"].stat().st_mtime)
    img = Image.fromarray(rgb).resize((input_size, input_size), Image.BILINEAR)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.asarray(img, dtype=np.float32)[None, ...])
    t0 = time.perf_counter()
    probs = model.predict(arr, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs, elapsed_ms


def available_models() -> list[str]:
    return [k for k in ("svm", "random_forest", "mobilenetv2") if MODEL_FILES[k].exists()]


def main() -> None:
    st.set_page_config(page_title="垃圾分类识别与投放提示系统", page_icon=None, layout="wide")
    st.title("垃圾分类识别与投放提示系统")
    st.caption("课程项目演示：SVM / 随机森林 / MobileNetV2 迁移学习")

    cn_path = MODELS_DIR / "class_names.json"
    if not cn_path.exists():
        st.error("未找到 models/class_names.json，请先训练模型："
                 "`python train_baseline.py` 或 `python train_cnn.py`。")
        st.stop()
    class_info = load_class_names(str(cn_path), cn_path.stat().st_mtime)
    if class_info.get("class_names") != features.CLASS_NAMES:
        st.error("models/class_names.json 的类别顺序与代码定义不一致，请重新训练模型。")
        st.stop()

    models = available_models()
    if not models:
        st.error("models/ 目录下没有可用模型。请先运行训练脚本。")
        st.code("python generate_dataset.py\npython train_baseline.py\npython train_cnn.py", language="bash")
        st.stop()

    with st.sidebar:
        st.header("设置")
        model_key = st.selectbox("选择模型", models, format_func=lambda k: MODEL_LABELS[k])
        meta = read_meta(model_key)
        threshold = get_threshold(model_key, meta or {})
        st.write(f"低置信度复核阈值：**{threshold:.3f}**")
        if model_key == "mobilenetv2":
            st.write(f"输入尺寸：{meta.get('input_size') if meta else '未知'}")
            st.write("预处理：mobilenet_v2.preprocess_input")
            st.write("预训练权重：ImageNet")
        else:
            st.write("输入特征：HSV 直方图 + 简化 HOG（1796 维）")
        st.divider()
        st.warning(
            "本系统使用程序化合成的虚拟数据训练，仅用于课程演示。\n\n"
            "虚拟测试结果不能代表真实垃圾图片上的准确率；"
            "垃圾分类规则可能因地区、物品状态不同而变化，本系统只提供辅助提示。"
        )

    uploaded = st.file_uploader("上传一张垃圾图片（jpg / jpeg / png）", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("请上传图片开始识别。可使用 dataset/test_clean 下的合成图片进行演示。")
        return

    try:
        image = Image.open(uploaded).convert("RGB")
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"图片无法读取或已损坏：{exc}")
        return

    rgb = np.asarray(image)
    left, right = st.columns([1.0, 1.2])

    with left:
        st.image(image, caption=f"上传图片：{uploaded.name}", use_container_width=True)

    with right:
        try:
            if model_key == "mobilenetv2":
                probs, elapsed_ms = predict_cnn(rgb)
            else:
                probs = predict_traditional(model_key, rgb)
                elapsed_ms = None
        except ModuleNotFoundError as exc:
            st.error(f"缺少运行依赖：{exc.name}。请执行 `python -m pip install -r requirements.txt`。")
            return
        except Exception as exc:
            st.error(f"预测失败：{exc}")
            return

        probs = np.asarray(probs, dtype=np.float64)
        if probs.shape[0] != len(features.CLASS_NAMES) or not np.isfinite(probs).all():
            st.error("模型输出维度或数值异常，请检查模型文件与类别顺序。")
            return
        probs = probs / max(probs.sum(), 1e-12)

        order = np.argsort(-probs)
        top1 = int(order[0])
        confidence = float(probs[top1])
        pred_name = features.CLASS_NAMES[top1]
        cn = features.CLASS_CN[pred_name]

        st.subheader("识别结果")
        st.metric(label="预测类别", value=f"{cn} ({pred_name})", delta=f"置信度 {confidence:.2%}")
        if confidence < threshold:
            st.warning(
                f"置信度 {confidence:.2%} 低于验证集阈值 {threshold:.3f}，建议人工复核后再投放。")

        st.write("Top-3 概率：")
        for idx in order[:3]:
            name = features.CLASS_NAMES[int(idx)]
            st.progress(float(probs[idx]), text=f"{features.CLASS_CN[name]}（{name}）：{probs[idx]:.2%}")

        st.info(ADVICE[pred_name])

        if elapsed_ms is not None:
            st.caption(f"本次推理耗时（含预处理）：{elapsed_ms:.1f} ms")
        else:
            st.caption("传统模型推理基于预提取的手工特征，单张耗时为毫秒级。")

    with st.expander("关于数据与使用边界"):
        st.markdown(
            "- 训练、验证和测试图片均由 `generate_dataset.py` 程序化合成，**不是真实垃圾照片**。\n"
            "- `test_hard` 是加入复杂合成背景的压力测试集，同样不代表真实场景。\n"
            "- 虚拟数据上的 Accuracy / F1 不能证明模型在真实垃圾图片上的准确率。\n"
            "- 垃圾分类规则受当地法规、物品材质和污染状态影响，请以当地分类指南为准。\n"
            "- 置信度低于验证集阈值的样本建议人工复核。")


if __name__ == "__main__":
    main()
