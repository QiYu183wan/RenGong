# -*- coding: utf-8 -*-
"""Gradio 演示界面：上传图片 -> 选择模型 -> 预测类别并给出投放建议。

启动方式（普通 Python 程序，不需要 streamlit 命令）：
    python app.py
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import joblib
import numpy as np

import features

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

MODEL_LABELS = {"SVM": "svm", "随机森林": "random_forest"}

ADVICE = {
    "recyclable": (
        "清空内容物并简单清洁，纸箱压扁、瓶罐尽量压扁后投入可回收物桶。\n\n"
        "注意：被油污严重污染的纸张、复合包装材料可能不属于可回收物，请以当地规定为准。"
    ),
    "kitchen": (
        "沥干水分并去除塑料包装袋后，投入厨余垃圾（湿垃圾）桶。\n\n"
        "注意：大骨头、贝壳、榴莲壳等在不同城市归类可能不同，请以当地规定为准。"
    ),
    "hazardous": (
        "保持物品完整，不要拆解、挤压或刺破，投入有害垃圾桶或社区回收点。\n\n"
        "注意：电池、灯管、过期药品等切勿混入其他垃圾或厨余垃圾。"
    ),
    "other": (
        "尽量沥干水分后投入其他垃圾（干垃圾）桶。\n\n"
        "注意：难以判断时请优先查询当地垃圾分类指南，避免误投。"
    ),
}

DATA_NOTICE = (
    "**数据说明**：本系统使用程序生成的虚拟图片训练，仅用于课程演示，"
    "不是真实垃圾照片。虚拟数据上的结果不能代表真实垃圾图片的识别准确率；"
    "垃圾分类规则可能因地区和物品状态不同而变化，系统只提供辅助提示。"
)

_MODEL_CACHE: dict[str, tuple] = {}


def load_model(model_key: str) -> tuple:
    """加载标准化器和模型，并用字典缓存，避免每次预测都读磁盘。"""
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    model_path = MODELS_DIR / f"{model_key}.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    missing = [str(p) for p in (model_path, scaler_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "未找到模型文件：\n"
            + "\n".join(missing)
            + "\n请先运行：python generate_dataset.py --seed 42，"
            "再运行：python train_models.py --seed 42"
        )

    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    _MODEL_CACHE[model_key] = (scaler, model)
    return scaler, model


def predict(image, model_label: str) -> str:
    """接收 PIL 图片和模型名称，返回 Markdown 格式的识别结果。"""
    if image is None:
        return "请先上传一张图片。"

    model_key = MODEL_LABELS.get(model_label, "svm")
    try:
        scaler, model = load_model(model_key)
    except Exception as exc:
        return f"模型加载失败：{exc}"

    try:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        feat = features.extract_features(rgb).reshape(1, -1)
        probs = np.asarray(model.predict_proba(scaler.transform(feat))[0], dtype=np.float64)
    except Exception as exc:
        return f"图片无法读取或预测失败：{exc}"

    if probs.shape[0] != len(features.CLASS_NAMES) or not np.isfinite(probs).all():
        return "模型输出维度或数值异常，请重新运行 train_models.py。"

    probs = probs / max(probs.sum(), 1e-12)
    top1 = int(np.argmax(probs))
    pred_name = features.CLASS_NAMES[top1]
    pred_cn = features.CLASS_CN[pred_name]
    confidence = float(probs[top1])

    lines = [
        f"### 识别结果：{pred_cn}（{pred_name}）",
        f"**置信度：{confidence:.2%}**",
        "",
        "**投放建议**",
        "",
        ADVICE[pred_name],
        "",
        "**四类概率**",
        "",
    ]
    for idx in np.argsort(-probs):
        name = features.CLASS_NAMES[int(idx)]
        lines.append(f"- {features.CLASS_CN[name]}（{name}）：{probs[idx]:.2%}")
    return "\n".join(lines)


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="上传一张图片（JPG / PNG）"),
        gr.Radio(list(MODEL_LABELS), value="SVM", label="选择模型"),
    ],
    outputs=gr.Markdown(label="识别结果与投放建议"),
    title="垃圾分类识别与投放提示系统",
    description="课程设计演示：HSV 颜色直方图 + 简化 HOG 特征，SVM / 随机森林。",
    article=DATA_NOTICE,
    flagging_mode="never",
    analytics_enabled=False,
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
