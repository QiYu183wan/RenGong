# -*- coding: utf-8 -*-
"""手工特征提取：HSV 颜色直方图 + 简化 HOG 梯度方向直方图。

注意：
    这里的 HOG 是为了课程实验手写的“简化 HOG”，并非 OpenCV/skimage 标准实现。
    它按固定 cell 划分、只做无符号梯度方向投票和 block L2 归一化，
    目的是给 SVM/随机森林提供可复现的纹理与形状描述子。

特征维度：
    HSV  : 16(H) + 8(S) + 8(V) = 32
    HOG  : 8x8 cells，9 bins，2x2 block，stride=1 => 7*7*36 = 1764
    总计 : 1796
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

# 与 generate_dataset.py 保持完全一致的类别顺序
CLASS_NAMES = ["recyclable", "kitchen", "hazardous", "other"]
CLASS_CN = {
    "recyclable": "可回收物",
    "kitchen": "厨余垃圾",
    "hazardous": "有害垃圾",
    "other": "其他垃圾",
}

# 特征配置版本号：改动特征实现时递增，使旧缓存自动失效
FEATURE_VERSION = "hsv16_s8_v8__hog64_c8_b9_v1"
COLOR_IMG_SIZE = 128      # 颜色直方图前统一缩放到该尺寸
HOG_IMG_SIZE = 64         # 简化 HOG 输入尺寸
HOG_CELL = 8              # cell 边长
HOG_BINS = 9              # 梯度方向 bin 数
HOG_BLOCK = 2             # block 包含的 cell 数
HSV_BINS = (16, 8, 8)

COLOR_DIM = sum(HSV_BINS)
HOG_CELLS = HOG_IMG_SIZE // HOG_CELL
HOG_BLOCKS = HOG_CELLS - HOG_BLOCK + 1
HOG_DIM = HOG_BLOCKS * HOG_BLOCKS * HOG_BLOCK * HOG_BLOCK * HOG_BINS
FEATURE_DIM = COLOR_DIM + HOG_DIM

assert COLOR_DIM == 32, COLOR_DIM
assert HOG_CELLS == 8 and HOG_BLOCKS == 7 and HOG_DIM == 1764, (HOG_CELLS, HOG_BLOCKS, HOG_DIM)


def load_bgr(path: str | Path) -> np.ndarray | None:
    """读取图片为 BGR ndarray。

    使用 np.fromfile + cv2.imdecode，避免 Windows 中文路径下 cv2.imread 失败。
    读取失败（损坏、空文件、非图片）时返回 None，由调用方明确处理。
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        return img
    except (OSError, ValueError, cv2.error):
        return None


def hsv_histogram(bgr: np.ndarray) -> np.ndarray:
    """HSV 三通道颜色直方图，各通道分别 L1 归一化后拼接。"""
    img = cv2.resize(bgr, (COLOR_IMG_SIZE, COLOR_IMG_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    feats = []
    for ch, bins, max_val in ((0, HSV_BINS[0], 180), (1, HSV_BINS[1], 256), (2, HSV_BINS[2], 256)):
        hist = cv2.calcHist([hsv], [ch], None, [bins], [0, max_val]).astype(np.float32).ravel()
        total = float(hist.sum())
        hist = hist / total if total > 0 else hist
        feats.append(hist)
    return np.concatenate(feats).astype(np.float32)


def simplified_hog(bgr: np.ndarray) -> np.ndarray:
    """简化 HOG：Sobel 梯度 -> 无符号方向 -> cell 直方图 -> block L2 归一化。

    边界处理：
        只取完整 cell（64/8=8），不使用 padding；
        2x2 block 以 stride=1 滑动，block 数 = 8-2+1 = 7，不存在越界。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (HOG_IMG_SIZE, HOG_IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = gray.astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = np.mod(ang, 180.0)  # 无符号梯度，范围 [0,180)

    bin_idx = np.minimum((ang / (180.0 / HOG_BINS)).astype(np.int32), HOG_BINS - 1)
    cell_hist = np.zeros((HOG_CELLS, HOG_CELLS, HOG_BINS), dtype=np.float32)
    for cy in range(HOG_CELLS):
        for cx in range(HOG_CELLS):
            ys, ye = cy * HOG_CELL, (cy + 1) * HOG_CELL
            xs, xe = cx * HOG_CELL, (cx + 1) * HOG_CELL
            m = mag[ys:ye, xs:xe]
            b = bin_idx[ys:ye, xs:xe]
            np.add.at(cell_hist[cy, cx], b.ravel(), m.ravel())

    blocks = []
    eps = 1e-6
    for by in range(HOG_BLOCKS):
        for bx in range(HOG_BLOCKS):
            block = cell_hist[by:by + HOG_BLOCK, bx:bx + HOG_BLOCK].ravel()
            norm = np.sqrt(float(np.dot(block, block)) + eps ** 2)
            blocks.append(block / max(norm, eps))
    return np.concatenate(blocks).astype(np.float32)


def extract_features_from_bgr(bgr: np.ndarray) -> np.ndarray:
    """单张 BGR 图片 -> 1796 维特征。"""
    feat = np.concatenate([hsv_histogram(bgr), simplified_hog(bgr)]).astype(np.float32)
    if feat.shape[0] != FEATURE_DIM:
        raise ValueError(f"特征维度异常: {feat.shape[0]} != {FEATURE_DIM}")
    return feat


def extract_features_from_path(path: str | Path) -> np.ndarray | None:
    """读取并提取单张图片特征；无法读取时返回 None。"""
    bgr = load_bgr(path)
    if bgr is None:
        return None
    return extract_features_from_bgr(bgr)


def _stat_signature(paths: Sequence[Path]) -> list[tuple[str, int, int]]:
    sig = []
    for p in paths:
        try:
            st = p.stat()
            sig.append((str(p.resolve()), int(st.st_mtime_ns), int(st.st_size)))
        except OSError:
            sig.append((str(p), -1, -1))
    return sig


def extract_features(
    paths: Sequence[str | Path],
    cache_path: str | Path | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """批量提取特征，支持带过期校验的缓存。

    返回：
        X          : (N, FEATURE_DIM) float32，无法读取的样本对应全 0 行
        valid_mask : (N,) bool，True 表示该样本读取成功
        bad_paths  : 无法读取的图片路径列表

    缓存过期判断依据：特征版本、路径顺序、文件 mtime_ns 与文件大小。
    任意一项变化都会重新提取，避免使用过期缓存。
    """
    path_list = [Path(p) for p in paths]
    signatures = _stat_signature(path_list)
    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as npz:
                cached_version = str(npz["version"].item())
                cached_paths = [str(x) for x in npz["paths"].tolist()]
                cached_sizes = npz["sizes"].astype(np.int64).tolist()
                cached_mtimes = npz["mtimes"].astype(np.int64).tolist()
                cached_X = npz["X"]
                cached_valid = npz["valid"].astype(bool)
            expected_paths = [s[0] for s in signatures]
            expected_sizes = [s[2] for s in signatures]
            expected_mtimes = [s[1] for s in signatures]
            if (cached_version == FEATURE_VERSION
                    and cached_paths == expected_paths
                    and cached_sizes == expected_sizes
                    and cached_mtimes == expected_mtimes
                    and cached_X.shape == (len(path_list), FEATURE_DIM)):
                if verbose:
                    print(f"[特征] 命中缓存 {cache_file}，共 {len(path_list)} 张")
                bad = [p for p, ok in zip(expected_paths, cached_valid) if not ok]
                return cached_X.astype(np.float32), cached_valid, bad
            if verbose:
                print(f"[特征] 缓存已过期，重新提取: {cache_file}")
        except (OSError, ValueError, KeyError, EOFError) as exc:
            if verbose:
                print(f"[特征] 缓存读取失败({exc})，重新提取")

    X = np.zeros((len(path_list), FEATURE_DIM), dtype=np.float32)
    valid = np.zeros(len(path_list), dtype=bool)
    bad_paths: list[str] = []
    total = len(path_list)
    for i, path in enumerate(path_list):
        bgr = load_bgr(path)
        if bgr is None:
            bad_paths.append(str(path))
            if verbose:
                print(f"[警告] 无法读取图片，已标记为无效样本: {path}")
            continue
        X[i] = extract_features_from_bgr(bgr)
        valid[i] = True
        if verbose and total >= 200 and (i + 1) % max(1, total // 10) == 0:
            print(f"[特征] 进度 {i + 1}/{total}")

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            X=X,
            valid=valid,
            paths=np.array([s[0] for s in signatures]),
            sizes=np.array([s[2] for s in signatures], dtype=np.int64),
            mtimes=np.array([s[1] for s in signatures], dtype=np.int64),
            version=np.array(FEATURE_VERSION),
        )
        tmp.replace(cache_file)
        if verbose:
            print(f"[特征] 已写入缓存 {cache_file}")

    return X, valid, bad_paths


def feature_config() -> dict:
    """返回特征配置，供模型元数据与 README 记录。"""
    return {
        "feature_version": FEATURE_VERSION,
        "color_dim": COLOR_DIM,
        "hog_dim": HOG_DIM,
        "feature_dim": FEATURE_DIM,
        "hsv_bins": list(HSV_BINS),
        "color_img_size": COLOR_IMG_SIZE,
        "hog_img_size": HOG_IMG_SIZE,
        "hog_cell": HOG_CELL,
        "hog_bins": HOG_BINS,
        "hog_block": HOG_BLOCK,
        "hog_note": "简化HOG，非标准库实现",
    }
