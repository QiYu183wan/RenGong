# -*- coding: utf-8 -*-
"""手工特征提取：HSV 颜色直方图 + 简化 HOG 梯度方向直方图。

说明：
    1. 本文件中的 HOG 是为课程实验手写的“简化 HOG”，
       不是 OpenCV / scikit-image 的标准实现，报告中不得写成标准 HOG。
    2. 只依赖 numpy 与 Pillow，不需要 OpenCV。
    3. 所有图片先统一尺寸；读取失败时返回 None，由调用方处理。
    4. 特征维度固定为 32(HSV) + 1764(HOG) = 1796 维。

特征维度：
    HSV  : 16(H) + 8(S) + 8(V) = 32
    HOG  : 8x8 个 cell，9 个方向 bin，2x2 个 cell 组成 block，步长 1
           => (8-2+1) * (8-2+1) * 2 * 2 * 9 = 7*7*36 = 1764
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

# 与 generate_dataset.py 保持完全一致的类别顺序
CLASS_NAMES = ["recyclable", "kitchen", "hazardous", "other"]
CLASS_CN = {
    "recyclable": "可回收物",
    "kitchen": "厨余垃圾",
    "hazardous": "有害垃圾",
    "other": "其他垃圾",
}

# 特征参数
COLOR_IMG_SIZE = 128      # 计算颜色直方图前缩放到的尺寸
HSV_BINS = (16, 8, 8)     # H / S / V 三个通道的直方图 bin 数
HOG_IMG_SIZE = 64         # 简化 HOG 输入尺寸
HOG_CELL = 8              # 每个 cell 的边长（像素）
HOG_BINS = 9              # 梯度方向 bin 数
HOG_BLOCK = 2             # 每个 block 包含的 cell 数

COLOR_DIM = sum(HSV_BINS)
HOG_CELLS = HOG_IMG_SIZE // HOG_CELL
HOG_BLOCKS = HOG_CELLS - HOG_BLOCK + 1
HOG_DIM = HOG_BLOCKS * HOG_BLOCKS * HOG_BLOCK * HOG_BLOCK * HOG_BINS
FEATURE_DIM = COLOR_DIM + HOG_DIM

assert COLOR_DIM == 32, COLOR_DIM
assert (HOG_CELLS, HOG_BLOCKS, HOG_DIM) == (8, 7, 1764), (HOG_CELLS, HOG_BLOCKS, HOG_DIM)


def load_rgb(path: str | Path) -> np.ndarray | None:
    """读取图片为 RGB ndarray。

    图片损坏、格式不支持或文件不存在时返回 None，
    由调用方决定是跳过样本还是给出错误提示。
    """
    try:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError, UnidentifiedImageError):
        return None


def hsv_histogram(rgb: np.ndarray) -> np.ndarray:
    """HSV 三通道颜色直方图（32 维）。

    先把图片缩放到 128x128，再转成 HSV 空间，
    三个通道分别统计直方图并做 L1 归一化，最后拼接。
    """
    img = Image.fromarray(rgb).resize((COLOR_IMG_SIZE, COLOR_IMG_SIZE), Image.BILINEAR)
    hsv = np.asarray(img.convert("HSV"), dtype=np.uint8)

    feats = []
    for channel, bins in enumerate(HSV_BINS):
        hist, _ = np.histogram(hsv[:, :, channel], bins=bins, range=(0, 256))
        hist = hist.astype(np.float32)
        total = float(hist.sum())
        feats.append(hist / total if total > 0 else hist)
    return np.concatenate(feats).astype(np.float32)


def simplified_hog(rgb: np.ndarray) -> np.ndarray:
    """简化 HOG：灰度图 -> 梯度 -> 方向直方图 -> block L2 归一化。

    实现步骤：
        1. 缩放到 64x64 灰度图，像素值归一化到 [0, 1]；
        2. 用 np.gradient 计算水平和垂直方向梯度；
        3. 由梯度得到幅值和方向（0~180 度的无符号方向）；
        4. 每个 8x8 的 cell 统计 9 个方向的幅值加权直方图；
        5. 每 2x2 个 cell 组成 block（步长 1），做 L2 归一化。
    共 7x7x36 = 1764 维。
    """
    gray = np.asarray(
        Image.fromarray(rgb).convert("L").resize((HOG_IMG_SIZE, HOG_IMG_SIZE), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # np.gradient 返回 (y 方向梯度, x 方向梯度)
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0  # 无符号梯度方向

    bin_idx = np.minimum((angle / (180.0 / HOG_BINS)).astype(np.int32), HOG_BINS - 1)

    cell_hist = np.zeros((HOG_CELLS, HOG_CELLS, HOG_BINS), dtype=np.float32)
    for cy in range(HOG_CELLS):
        for cx in range(HOG_CELLS):
            ys, ye = cy * HOG_CELL, (cy + 1) * HOG_CELL
            xs, xe = cx * HOG_CELL, (cx + 1) * HOG_CELL
            mag_cell = magnitude[ys:ye, xs:xe]
            bin_cell = bin_idx[ys:ye, xs:xe]
            np.add.at(cell_hist[cy, cx], bin_cell.ravel(), mag_cell.ravel())

    blocks = []
    eps = 1e-6
    for by in range(HOG_BLOCKS):
        for bx in range(HOG_BLOCKS):
            block = cell_hist[by:by + HOG_BLOCK, bx:bx + HOG_BLOCK].ravel()
            norm = float(np.sqrt(np.dot(block, block) + eps * eps))
            blocks.append(block / max(norm, eps))
    return np.concatenate(blocks).astype(np.float32)


def extract_features(rgb: np.ndarray) -> np.ndarray:
    """单张 RGB 图片 -> 1796 维特征向量。"""
    feat = np.concatenate([hsv_histogram(rgb), simplified_hog(rgb)]).astype(np.float32)
    if feat.shape[0] != FEATURE_DIM:
        raise ValueError(f"特征维度异常: {feat.shape[0]} != {FEATURE_DIM}")
    return feat


def extract_features_from_path(path: str | Path) -> np.ndarray | None:
    """读取图片并提取特征；图片无法读取时返回 None。"""
    rgb = load_rgb(path)
    if rgb is None:
        return None
    return extract_features(rgb)
