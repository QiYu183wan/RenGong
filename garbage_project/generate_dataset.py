# -*- coding: utf-8 -*-
"""垃圾分类虚拟数据集生成器。

本脚本按固定类别顺序生成四类程序化合成示意图：
    recyclable(可回收物) / kitchen(厨余垃圾) / hazardous(有害垃圾) / other(其他垃圾)

重要说明：
    图片是程序化合成的虚拟示意图，不是真实垃圾照片，不能用于证明真实场景精度。
    test_hard 是带复杂合成背景的压力测试集，也不是真实场景测试。

可复现性：
    Python random 与 NumPy 使用两个相互独立的随机数种子（seed 派生，NumPy 使用 seed+5000）。
    每个 split 在生成前会清理旧目录，避免旧文件残留导致样本数量不准确。
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# 全局统一的类别顺序，所有脚本必须保持一致
CLASS_NAMES = ["recyclable", "kitchen", "hazardous", "other"]
CLASS_CN = {
    "recyclable": "可回收物",
    "kitchen": "厨余垃圾",
    "hazardous": "有害垃圾",
    "other": "其他垃圾",
}

# 每类的主色调候选（RGB），用于增加类内多样性
PALETTES = {
    "recyclable": [
        (40, 110, 200), (30, 150, 220), (70, 180, 230),
        (150, 200, 240), (180, 185, 190), (60, 130, 170),
    ],
    "kitchen": [
        (120, 180, 60), (200, 190, 50), (150, 110, 50),
        (90, 150, 50), (220, 160, 60), (170, 140, 70),
    ],
    "hazardous": [
        (200, 40, 45), (220, 80, 40), (180, 30, 60),
        (230, 120, 50), (160, 40, 40), (210, 60, 30),
    ],
    "other": [
        (140, 140, 135), (170, 165, 155), (110, 105, 100),
        (190, 185, 175), (120, 110, 100), (160, 150, 140),
    ],
}


def jitter_color(color: tuple[int, int, int], rng: random.Random, delta: int = 22) -> tuple[int, int, int]:
    """在 RGB 三个通道上做小幅随机扰动，保证同类颜色有变化。"""
    return tuple(int(np.clip(c + rng.randint(-delta, delta), 0, 255)) for c in color)


def shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """按比例调亮/调暗颜色。"""
    return tuple(int(np.clip(c * factor, 0, 255)) for c in color)


def make_background(size: int, hard: bool, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """生成背景。clean 为浅色纯净背景，hard 为多色块 + 噪声的复杂背景。"""
    if not hard:
        base = rng.randint(205, 245)
        img = Image.new("RGB", (size, size), (base, base, base - rng.randint(0, 8)))
        draw = ImageDraw.Draw(img, "RGBA")
        # 轻微的桌面渐变与纹理
        for i in range(0, size, 4):
            alpha = int(10 * (1 - i / size))
            draw.line([(0, i), (size, i)], fill=(0, 0, 0, alpha), width=4)
        arr = np.asarray(img).astype(np.float32)
        arr += np_rng.normal(0, 2.5, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return img

    # 复杂背景：低饱和底色 + 随机几何色块，模拟杂乱台面
    base = tuple(rng.randint(60, 190) for _ in range(3))
    img = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(rng.randint(9, 16)):
        color = tuple(rng.randint(40, 230) for _ in range(3)) + (rng.randint(90, 190),)
        x0, y0 = rng.randint(-size // 3, size), rng.randint(-size // 3, size)
        w, h = rng.randint(size // 8, size // 2), rng.randint(size // 8, size // 2)
        shape = rng.choice(["ellipse", "rect", "line"])
        if shape == "ellipse":
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=color)
        elif shape == "rect":
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=color)
        else:
            draw.line([(x0, y0), (x0 + w, y0 + h)], fill=color, width=rng.randint(2, 10))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    arr = np.asarray(img).astype(np.float32)
    arr += np_rng.normal(0, 7.0, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def draw_bottle(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """可回收物：饮料瓶。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = size // 2
    bw, bh = int(size * 0.28), int(size * 0.50)
    left, right = cx - bw // 2, cx + bw // 2
    top, bottom = int(size * 0.30), int(size * 0.30) + bh
    d.rounded_rectangle([left, top, right, bottom], radius=int(bw * 0.18),
                        fill=color + (235,), outline=shade(color, 0.7) + (255,), width=2)
    # 瓶颈与瓶盖
    neck_w = int(bw * 0.45)
    d.rectangle([cx - neck_w // 2, top - int(size * 0.10), cx + neck_w // 2, top],
                fill=color + (235,), outline=shade(color, 0.7) + (255,))
    d.rectangle([cx - neck_w // 2, top - int(size * 0.14), cx + neck_w // 2, top - int(size * 0.10)],
                fill=shade(color, 0.55) + (255,))
    # 标签与高光
    d.rounded_rectangle([left + 4, top + bh * 0.35, right - 4, top + bh * 0.62],
                        radius=4, fill=(245, 245, 240, 235))
    for k in range(2):
        y = top + bh * (0.42 + 0.08 * k)
        d.line([(left + bw * 0.18, y), (right - bw * 0.18, y)], fill=(120, 130, 140, 220), width=2)
    d.rounded_rectangle([left + bw * 0.12, top + bh * 0.10, left + bw * 0.28, bottom - bh * 0.10],
                        radius=int(bw * 0.08), fill=(255, 255, 255, 70))
    return layer


def draw_can(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """可回收物：易拉罐。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = size // 2
    bw, bh = int(size * 0.26), int(size * 0.46)
    left, right = cx - bw // 2, cx + bw // 2
    top, bottom = int(size * 0.32), int(size * 0.32) + bh
    body = shade(color, 1.15)
    d.rounded_rectangle([left, top, right, bottom], radius=int(bw * 0.12),
                        fill=body + (245,), outline=(120, 125, 130, 255), width=2)
    d.ellipse([left, top - int(bw * 0.10), right, top + int(bw * 0.12)],
              fill=(200, 205, 210, 255), outline=(130, 135, 140, 255))
    d.ellipse([left + bw // 3, top - 2, right - bw // 3, top + int(bw * 0.05)],
              fill=(90, 95, 100, 255))
    d.rectangle([left + 2, top + bh * 0.45, right - 2, top + bh * 0.68], fill=(240, 240, 235, 240))
    d.rectangle([left + 2, top + bh * 0.50, right - 2, top + bh * 0.56], fill=shade(color, 0.8) + (240,))
    return layer


def draw_paper(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """可回收物：纸盒/纸张。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.44), int(size * 0.34)
    skew = int(size * 0.03)
    pts = [
        (cx - w // 2 + skew, cy - h // 2),
        (cx + w // 2, cy - h // 2 + skew // 2),
        (cx + w // 2 - skew, cy + h // 2),
        (cx - w // 2, cy + h // 2 - skew // 2),
    ]
    paper = (235, 230, 215) if color[0] > 100 else (220, 225, 230)
    d.polygon(pts, fill=paper + (250,))
    d.line(pts + [pts[0]], fill=(150, 145, 135, 255), width=2)
    for k in range(4):
        y = cy - h // 2 + int(h * (0.22 + 0.15 * k))
        d.line([(cx - w // 3, y), (cx + w // 3, y)], fill=(120, 120, 115, 200), width=2)
    return layer


def draw_banana(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """厨余垃圾：香蕉皮/果皮弧形。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    r = int(size * 0.20)
    width = int(size * 0.075)
    box = [cx - r, cy - r, cx + r, cy + r]
    d.arc(box, start=200, end=340, fill=color + (250,), width=width)
    tip = shade(color, 0.6)
    for ang in (200, 340):
        a = np.deg2rad(ang)
        px, py = cx + r * np.cos(a), cy + r * np.sin(a)
        d.ellipse([px - width * 0.6, py - width * 0.6, px + width * 0.6, py + width * 0.6],
                  fill=tip + (255,))
    # 高光弧线
    d.arc([cx - r + width // 3, cy - r + width // 3, cx + r - width // 3, cy + r - width // 3],
          start=210, end=330, fill=(255, 255, 255, 90), width=max(2, width // 4))
    return layer


def draw_apple_core(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """厨余垃圾：果核/果肉。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.30), int(size * 0.40)
    pts = [
        (cx - w // 2, cy - h // 2),
        (cx + w // 2, cy - h // 2 + int(h * 0.06)),
        (cx + int(w * 0.22), cy - int(h * 0.10)),
        (cx + int(w * 0.32), cy + int(h * 0.10)),
        (cx + int(w * 0.12), cy + h // 2),
        (cx - int(w * 0.10), cy + h // 2),
        (cx - int(w * 0.34), cy + int(h * 0.08)),
        (cx - int(w * 0.22), cy - int(h * 0.12)),
    ]
    d.polygon(pts, fill=color + (245,), outline=shade(color, 0.65) + (255,))
    d.line([(cx, cy - h // 2), (cx + int(size * 0.03), cy - h // 2 - int(size * 0.10))],
           fill=(100, 70, 40, 255), width=max(2, int(size * 0.012)))
    for dx in (-1, 1):
        d.ellipse([cx + dx * int(w * 0.10) - 4, cy - 3, cx + dx * int(w * 0.10) + 4, cy + 5],
                  fill=(70, 45, 30, 255))
    return layer


def draw_leaf(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """厨余垃圾：菜叶。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.34), int(size * 0.48)
    d.ellipse([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2],
              fill=color + (240,), outline=shade(color, 0.65) + (255,), width=2)
    d.line([(cx, cy - h // 2), (cx, cy + h // 2)], fill=shade(color, 0.55) + (255,), width=2)
    for k in range(1, 5):
        y = cy - h // 2 + int(h * 0.2 * k)
        d.line([(cx, y), (cx - w // 3, y - h // 10)], fill=shade(color, 0.7) + (220,), width=2)
        d.line([(cx, y), (cx + w // 3, y - h // 10)], fill=shade(color, 0.7) + (220,), width=2)
    return layer


def draw_battery(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """有害垃圾：电池。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.26), int(size * 0.46)
    left, right = cx - w // 2, cx + w // 2
    top, bottom = cy - h // 2, cy + h // 2
    d.rounded_rectangle([left, top, right, bottom], radius=int(w * 0.12),
                        fill=shade(color, 0.9) + (250,), outline=(60, 55, 55, 255), width=2)
    d.rectangle([cx - int(w * 0.18), top - int(size * 0.045), cx + int(w * 0.18), top + 2],
                fill=(185, 185, 190, 255))
    d.rectangle([left + 3, top + int(h * 0.12), right - 3, top + int(h * 0.34)],
                fill=(245, 245, 240, 245))
    # 警示三角
    tri = [(cx, top + int(h * 0.17)), (cx - int(w * 0.16), top + int(h * 0.31)),
           (cx + int(w * 0.16), top + int(h * 0.31))]
    d.polygon(tri, fill=(30, 30, 30, 255))
    d.polygon([(cx, top + int(h * 0.20)), (cx - int(w * 0.09), top + int(h * 0.29)),
               (cx + int(w * 0.09), top + int(h * 0.29))], fill=(245, 245, 240, 255))
    d.line([(cx, top + int(h * 0.225)), (cx, top + int(h * 0.265))], fill=(30, 30, 30, 255), width=2)
    d.ellipse([cx - 2, top + int(h * 0.272), cx + 2, top + int(h * 0.278)], fill=(30, 30, 30, 255))
    d.rectangle([left + 3, bottom - int(h * 0.16), right - 3, bottom - int(h * 0.06)],
                fill=(50, 50, 50, 255))
    return layer


def draw_medicine(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """有害垃圾：过期药品瓶。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.30), int(size * 0.44)
    left, right = cx - w // 2, cx + w // 2
    top, bottom = cy - h // 2, cy + h // 2
    d.rounded_rectangle([left, top + int(h * 0.12), right, bottom], radius=int(w * 0.12),
                        fill=color + (235,), outline=shade(color, 0.65) + (255,), width=2)
    d.rectangle([cx - int(w * 0.30), top, cx + int(w * 0.30), top + int(h * 0.14)],
                fill=(240, 240, 235, 255), outline=(160, 160, 155, 255))
    d.rounded_rectangle([left + 4, cy - int(h * 0.06), right - 4, cy + int(h * 0.22)],
                        radius=4, fill=(250, 250, 245, 245))
    # 红十字
    d.rectangle([cx - int(w * 0.05), cy - 2, cx + int(w * 0.05), cy + int(h * 0.16)],
                fill=(200, 35, 35, 255))
    d.rectangle([cx - int(w * 0.12), cy + int(h * 0.045), cx + int(w * 0.12), cy + int(h * 0.075)],
                fill=(200, 35, 35, 255))
    return layer


def draw_tube(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """有害垃圾：荧光灯管/温度计。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.50), int(size * 0.10)
    d.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2],
                        radius=h // 2, fill=(235, 240, 240, 235), outline=(150, 160, 165, 255), width=2)
    d.rounded_rectangle([cx - w // 2, cy - h // 2, cx - w // 2 + int(w * 0.18), cy + h // 2],
                        radius=h // 2, fill=shade(color, 0.9) + (255,))
    d.rounded_rectangle([cx + w // 2 - int(w * 0.18), cy - h // 2, cx + w // 2, cy + h // 2],
                        radius=h // 2, fill=shade(color, 0.9) + (255,))
    d.line([(cx - w // 2 + int(w * 0.22), cy), (cx + w // 2 - int(w * 0.22), cy)],
           fill=shade(color, 0.8) + (220,), width=max(2, h // 4))
    return layer


def draw_crumpled(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """其他垃圾：揉皱纸团。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    r = int(size * 0.24)
    for i in range(7):
        pts = []
        base_r = r * rng.uniform(0.72, 1.05)
        offset = rng.uniform(0, 2 * np.pi)
        for k in range(rng.randint(5, 7)):
            ang = offset + 2 * np.pi * k / 6
            rr = base_r * rng.uniform(0.72, 1.12)
            pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
        fill = shade(color, rng.uniform(0.75, 1.18))
        d.polygon(pts, fill=fill + (150,), outline=(90, 88, 85, 180))
    for _ in range(4):
        x0, y0 = cx + rng.randint(-r, r), cy + rng.randint(-r, r)
        x1, y1 = cx + rng.randint(-r, r), cy + rng.randint(-r, r)
        d.line([(x0, y0), (x1, y1)], fill=(90, 88, 85, 160), width=1)
    return layer


def draw_shard(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """其他垃圾：陶瓷碎片。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    pts = []
    n = rng.randint(6, 8)
    for k in range(n):
        ang = 2 * np.pi * k / n
        rr = size * rng.uniform(0.16, 0.26)
        pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
    d.polygon(pts, fill=shade(color, 1.2) + (245,), outline=(100, 100, 100, 255))
    d.line([pts[0], pts[n // 2]], fill=(110, 110, 110, 200), width=2)
    return layer


def draw_butt(size: int, color: tuple[int, int, int], rng: random.Random) -> Image.Image:
    """其他垃圾：烟头。"""
    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = size // 2, size // 2
    w, h = int(size * 0.52), int(size * 0.09)
    d.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2],
                        radius=h // 2, fill=(222, 205, 170, 250), outline=(170, 155, 125, 255))
    d.rounded_rectangle([cx - w // 2, cy - h // 2, cx - w // 2 + int(w * 0.22), cy + h // 2],
                        radius=h // 2, fill=(90, 80, 70, 255))
    d.ellipse([cx - w // 2 + int(w * 0.16), cy - h // 3, cx - w // 2 + int(w * 0.28), cy + h // 3],
              fill=(230, 120, 40, 255))
    d.rectangle([cx + w // 2 - int(w * 0.08), cy - h // 2, cx + w // 2, cy + h // 2],
                fill=(130, 130, 130, 255))
    return layer


OBJECT_DRAWERS = {
    "recyclable": [draw_bottle, draw_can, draw_paper],
    "kitchen": [draw_banana, draw_apple_core, draw_leaf],
    "hazardous": [draw_battery, draw_medicine, draw_tube],
    "other": [draw_crumpled, draw_shard, draw_butt],
}


def compose_object(background: Image.Image, obj: Image.Image, hard: bool,
                   rng: random.Random) -> Image.Image:
    """旋转透明物体层并贴到背景上。

    关键修复点：
        1. 物体画在 RGBA 透明层上，使用 alpha_composite 贴图，避免透明边变黑；
        2. rotate(expand=True) 后再按目标尺寸缩放，避免旋转后边角被裁切；
        3. 贴图前收缩到画布范围内，保证不会因越界产生黑边/裁切。
    """
    size = background.size[0]
    angle = rng.uniform(-65, 65) if hard else rng.uniform(-30, 30)
    obj = obj.rotate(angle, expand=True, resample=Image.BICUBIC)
    target = int(size * rng.uniform(0.52, 0.76))
    ow, oh = obj.size
    scale = target / max(ow, oh)
    obj = obj.resize((max(1, int(ow * scale)), max(1, int(oh * scale))), Image.LANCZOS)

    bg = background.convert("RGBA")
    # 柔和阴影，增强与背景的层次
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sw, sh = obj.size
    sd.ellipse([size // 2 - sw // 3, size // 2 + sh // 3,
                size // 2 + sw // 3, size // 2 + sh // 2], fill=(0, 0, 0, 60))
    shadow = shadow.filter(ImageFilter.GaussianBlur(4))
    bg = Image.alpha_composite(bg, shadow)

    margin_x = max(0, size - obj.size[0])
    margin_y = max(0, size - obj.size[1])
    jitter_ratio = 0.10 if hard else 0.05
    ox = int(rng.uniform(0, margin_x) * jitter_ratio + margin_x / 2)
    oy = int(rng.uniform(0, margin_y) * jitter_ratio + margin_y / 2)
    ox = min(max(0, ox), size - obj.size[0])
    oy = min(max(0, oy), size - obj.size[1])
    bg.alpha_composite(obj, (ox, oy))
    return bg.convert("RGB")


def post_process(img: Image.Image, hard: bool, rng: random.Random,
                 np_rng: np.random.Generator) -> Image.Image:
    """亮度/对比度抖动、轻微模糊与高斯噪声。"""
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.88, 1.12))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.88, 1.12))
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.8)))
    arr = np.asarray(img).astype(np.float32)
    sigma = rng.uniform(4.0, 9.0) if hard else rng.uniform(2.0, 5.0)
    arr += np_rng.normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def generate_split(split_dir: Path, split: str, per_class: int, size: int,
                   hard: bool, seed: int, verbose: bool = True) -> dict[str, int]:
    """生成一个 split，返回 {类别: 数量}。"""
    if split_dir.exists():
        shutil.rmtree(split_dir)  # 清理旧文件，保证数量准确
    split_dir.mkdir(parents=True)
    for cls in CLASS_NAMES:
        (split_dir / cls).mkdir()

    for class_idx, cls in enumerate(CLASS_NAMES):
        for i in range(per_class):
            # 每个样本使用由全局种子派生的独立随机源，保证可复现且互不干扰
            img_seed = seed + class_idx * 100000 + i
            rng = random.Random(img_seed)
            np_rng = np.random.default_rng(img_seed + 5000)

            background = make_background(size, hard, rng, np_rng)
            drawer = rng.choice(OBJECT_DRAWERS[cls])
            color = jitter_color(rng.choice(PALETTES[cls]), rng)
            obj = drawer(size, color, rng)
            img = compose_object(background, obj, hard, rng)
            img = post_process(img, hard, rng, np_rng)
            img.save(split_dir / cls / f"{cls}_{i:04d}.png", format="PNG")
        if verbose:
            print(f"[生成] {split:10s} {cls:10s} ({CLASS_CN[cls]}) : {per_class} 张")

    return {cls: len(list((split_dir / cls).glob("*.png"))) for cls in CLASS_NAMES}


def write_counts(dataset_dir: Path, counts: dict[str, dict[str, int]]) -> None:
    """写出每个 split、每个类别的图片数量统计 CSV。"""
    csv_path = dataset_dir / "dataset_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class", "class_cn", "count"])
        for split, per_class in counts.items():
            for cls in CLASS_NAMES:
                writer.writerow([split, cls, CLASS_CN[cls], per_class[cls]])
        writer.writerow(["total", "all", "全部", sum(sum(v.values()) for v in counts.values())])
    print(f"[统计] 已写出 {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成垃圾分类虚拟数据集")
    parser.add_argument("--out", type=str, default=str(Path(__file__).parent / "dataset"),
                        help="数据集根目录，默认 ./dataset")
    parser.add_argument("--train", type=int, default=400, help="每类训练集数量，默认 400")
    parser.add_argument("--val", type=int, default=60, help="每类验证集数量，默认 60")
    parser.add_argument("--test-clean", type=int, default=100, help="每类标准测试集数量，默认 100")
    parser.add_argument("--test-hard", type=int, default=100, help="每类复杂背景测试集数量，默认 100")
    parser.add_argument("--image-size", type=int, default=224, help="图片边长，默认 224")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--quick", action="store_true", help="快速冒烟测试：每类 train=12, val=4, test=4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.train, args.val, args.test_clean, args.test_hard = 12, 4, 4, 4

    dataset_dir = Path(args.out).resolve()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print(f"[信息] 输出目录: {dataset_dir}")
    print(f"[信息] 类别顺序: {CLASS_NAMES}")
    print(f"[信息] 每类数量: train={args.train}, val={args.val}, "
          f"test_clean={args.test_clean}, test_hard={args.test_hard}")
    print(f"[信息] 随机种子: {args.seed} (NumPy 使用 seed+5000 派生，相互独立)")

    specs = [
        ("train", args.train, False),
        ("val", args.val, False),
        ("test_clean", args.test_clean, False),
        ("test_hard", args.test_hard, True),
    ]
    counts: dict[str, dict[str, int]] = {}
    for split, per_class, hard in specs:
        print(f"\n[开始] 生成 {split} ...")
        counts[split] = generate_split(dataset_dir / split, split, per_class,
                                       args.image_size, hard, args.seed)

    write_counts(dataset_dir, counts)
    print("\n[完成] 数据生成结束，数量统计：")
    for split, per_class in counts.items():
        print(f"  {split:10s} " + "  ".join(f"{c}={n}" for c, n in per_class.items()))
    print("\n[提醒] 以上图片均为程序化合成示意图，不代表真实垃圾照片。")


if __name__ == "__main__":
    main()
