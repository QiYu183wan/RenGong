# -*- coding: utf-8 -*-
"""Streamlit 演示界面：上传图片 -> 选择模型 -> 预测类别并给出投放建议。

启动方式：
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import features

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

MODEL_LABELS = {
    "svm": "SVM",
    "random_forest": "随机森林",
}

ADVICE = {
    "recyclable": (
        "**可回收物**：清空内容物并简单清洁，纸箱压扁、瓶罐尽量压扁后投入可回收物桶。\n\n"
        "注意：被油污严重污染的纸张、复合包装材料可能不属于可回收物，请以当地规定为准。"
    ),
    "kitchen": (
        "**厨余垃圾**：沥干水分并去除塑料包装袋后，投入厨余垃圾（湿垃圾）桶。\n\n"
        "注意：大骨头、贝壳、榴莲壳等在不同城市归类可能不同，请以当地规定为准。"
    ),
    "hazardous": (
        "**有害垃圾**：保持物品完整，不要拆解、挤压或刺破，投入有害垃圾桶或社区回收点。\n\n"
        "注意：电池、灯管、过期药品等切勿混入其他垃圾或厨余垃圾。"
    ),
    "other": (
        "**其他垃圾**：尽量沥干水分后投入其他垃圾（干垃圾）桶。\n\n"
        "注意：难以判断时请优先查询当地垃圾分类指南，避免误投。"
    ),
}


@st.cache_resource(show_spinner=False)
def load_joblib(path_str: str, _mtime: float):
    """按文件修改时间缓存模型，避免每次交互都重新加载。"""
    return joblib.load(path_str)


def main() -> None:
    st.set_page_config(page_title="垃圾分类识别与投放提示系统", layout="wide")
    st.title("垃圾分类识别与投放提示系统")
    st.caption("课程设计演示：HSV 颜色直方图 + 简化 HOG 特征，SVM / 随机森林")

    with st.sidebar:
        st.header("设置")
        model_key = st.selectbox(
            "选择模型", list(MODEL_LABELS), format_func=lambda k: MODEL_LABELS[k])
        st.write("输入特征：HSV 颜色直方图（32 维）+ 简化 HOG（1764 维）")
        st.divider()
        st.warning(
            "本系统使用程序生成的虚拟图片训练，仅用于课程演示。\n\n"
            "虚拟数据上的结果不能代表真实垃圾图片的识别准确率；"
            "垃圾分类规则可能因地区、物品状态不同而变化，本系统只提供辅助提示。"
        )

    model_path = MODELS_DIR / f"{model_key}.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    if not model_path.exists() or not scaler_path.exists():
        st.error(
            "未找到模型文件，请先按以下顺序运行脚本：\n\n"
            "```\npython generate_dataset.py --seed 42\npython train_models.py --seed 42\n```"
        )
        return

    try:
        scaler = load_joblib(str(scaler_path), scaler_path.stat().st_mtime)
        model = load_joblib(str(model_path), model_path.stat().st_mtime)
    except Exception as exc:  # 模型文件损坏或版本不匹配
        st.error(f"模型加载失败：{exc}\n\n请重新运行 train_models.py。")
        return

    uploaded = st.file_uploader("上传一张图片（JPG 或 PNG）", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("请上传图片开始识别。可以使用 dataset/test_clean 下的虚拟图片进行演示。")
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
        st.image(image, caption=f"上传图片：{uploaded.name}")

    with right:
        try:
            feat = features.extract_features(rgb).reshape(1, -1)
            probs = np.asarray(model.predict_proba(scaler.transform(feat))[0], dtype=np.float64)
        except Exception as exc:
            st.error(f"预测失败：{exc}")
            return

        if probs.shape[0] != len(features.CLASS_NAMES) or not np.isfinite(probs).all():
            st.error("模型输出维度或数值异常，请重新训练模型。")
            return

        probs = probs / max(probs.sum(), 1e-12)
        top1 = int(np.argmax(probs))
        pred_name = features.CLASS_NAMES[top1]
        pred_cn = features.CLASS_CN[pred_name]
        confidence = float(probs[top1])

        st.subheader("识别结果")
        st.metric(label="预测类别", value=f"{pred_cn}（{pred_name}）",
                  delta=f"置信度 {confidence:.2%}")
        st.info(ADVICE[pred_name])

        st.write("四类概率：")
        for idx in np.argsort(-probs):
            name = features.CLASS_NAMES[int(idx)]
            st.progress(float(probs[idx]),
                        text=f"{features.CLASS_CN[name]}（{name}）：{probs[idx]:.2%}")

    with st.expander("关于数据与使用边界"):
        st.markdown(
            "- 训练、验证和测试图片均由 `generate_dataset.py` 程序生成，**不是真实垃圾照片**。\n"
            "- `test_hard` 是加入复杂背景后的虚拟压力测试集，同样不代表真实场景。\n"
            "- 虚拟数据上的 Accuracy / F1 不能证明模型在真实垃圾图片上的准确率。\n"
            "- 垃圾分类规则受当地规定、物品材质和污染状态影响，请以当地分类指南为准。"
        )


if __name__ == "__main__":
    main()
