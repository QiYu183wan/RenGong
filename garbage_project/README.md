# 基于机器学习的垃圾分类识别与投放提示系统

课程设计项目：使用 HSV 颜色直方图与简化 HOG 特征，训练 SVM 和随机森林两种传统机器学习模型，并通过 Gradio 页面完成图片上传识别与投放提示。

| 项目 | 内容 |
|---|---|
| 专业 | 计算机科学与技术 |
| 班级 | 24计算机科学与技术本3 |
| 姓名 | 曹一文 |
| 学号 | 24210816266 |
| 指导教师 | 董宁 |
| 时间 | 2026年12月 |

---

## 1. 重要数据声明

- 本项目**没有真实垃圾照片，也没有下载外部数据集**，全部图片由 `generate_dataset.py` 程序生成，只是虚拟示意图。
- 每类使用不同物体原型和主色调，并加入旋转、缩放、位置抖动、亮度/对比度变化、模糊和高斯噪声；`test_hard` 额外叠加随机几何色块背景，属于虚拟复杂场景，**不是真实场景测试**。
- 因此，虚拟数据上的 Accuracy / F1 **不能证明模型能够准确识别真实垃圾图片**，只能说明算法流程在该虚拟数据上的表现。
- 垃圾分类规则可能因地区规定、物品材质和污染状态不同而变化，系统只提供辅助提示，不能替代当地分类指南。

四个类别及顺序在所有脚本中保持一致：

| 索引 | 目录名 | 中文名 |
|---|---|---|
| 0 | recyclable | 可回收物 |
| 1 | kitchen | 厨余垃圾 |
| 2 | hazardous | 有害垃圾 |
| 3 | other | 其他垃圾 |

---

## 2. 环境与依赖

- 操作系统：Windows
- 开发工具：PyCharm
- Python：3.12
- 不需要 TensorFlow、PyTorch、CUDA 或 GPU

依赖（见 `requirements.txt`）：

```text
numpy
Pillow
scikit-learn
matplotlib
joblib
gradio
```

安装：

```powershell
cd garbage_project
python -m pip install -r requirements.txt
```

---

## 3. 快速开始

### 3.1 小样本快速测试（建议第一次运行）

```powershell
python generate_dataset.py --quick --out dataset_smoke --seed 42
python train_models.py --dataset dataset_smoke --models models_smoke --output output_smoke --seed 42
```

`--quick` 表示每类 train 12 张、val 4 张、test_clean 4 张、test_hard 4 张。该结果只用于确认程序可以正常运行，**不作为实验结论**。

### 3.2 生成完整数据

```powershell
python generate_dataset.py --seed 42
```

默认每类数量：train 400、val 60、test_clean 100、test_hard 100，四类共 2640 张，图片边长 224。生成完成后会打印各类别数量，并写入 `dataset/dataset_counts.csv`。

也可以自定义数量：

```powershell
python generate_dataset.py --train 200 --val 40 --test-clean 60 --test-hard 60 --seed 42
```

### 3.3 训练与评估

```powershell
python train_models.py --seed 42
```

脚本会：

1. 从 `dataset/train` 读取训练图片并提取特征；
2. 仅在训练集上拟合 StandardScaler；
3. 训练 SVM 与随机森林；
4. 在 `test_clean` 和 `test_hard` 上计算 Accuracy、宏平均 Precision/Recall/F1；
5. 保存模型、指标 CSV/JSON 和混淆矩阵图片。

### 3.4 启动演示界面

```powershell
python app.py
```

Gradio 是一个普通 Python 程序，启动后浏览器会打开 `http://127.0.0.1:7860`。上传 JPG/PNG 图片，选择 SVM 或随机森林，即可看到预测类别、置信度、四类概率和投放建议。

---

## 4. 项目结构

```
garbage_project/
  generate_dataset.py     # 虚拟数据生成
  features.py             # HSV 直方图 + 简化 HOG 特征
  train_models.py         # SVM / 随机森林训练与评估
  app.py                  # Gradio 上传识别页面
  requirements.txt
  README.md
  .gitignore
  report/
    项目报告.md
    答辩PPT大纲.md
  dataset/                # 运行生成脚本后产生
    train/<类别>/
    val/<类别>/
    test_clean/<类别>/
    test_hard/<类别>/
    dataset_counts.csv
  models/                 # 训练后产生
  output/                 # 指标与混淆矩阵
```

`dataset/`、`models/`、`output/` 默认不提交到 Git。

---

## 5. 虚拟数据生成规则

`generate_dataset.py` 为四个类别分别设计了物体原型：

| 类别 | 物体原型 | 主色调 |
|---|---|---|
| recyclable | 饮料瓶、易拉罐、纸盒 | 蓝、青、银灰 |
| kitchen | 香蕉皮、果核、菜叶 | 绿、黄、棕 |
| hazardous | 电池、药品瓶、灯管 | 红、橙、深红 |
| other | 揉皱纸团、陶瓷碎片、烟头 | 灰、米色、棕灰 |

随机化因素：

- 每类随机选择物体子类型；
- 主色调在 RGB 三通道上做 ±22 扰动；
- 旋转：标准集 ±30°，复杂集 ±65°；
- 缩放：目标尺寸为画布的 52%–76%；
- 位置抖动：标准集 5%，复杂集 10%；
- 亮度与对比度各在 0.88–1.12 之间随机变化；
- 35% 概率加入轻微高斯模糊；
- 高斯噪声：标准集 σ=2–5，复杂集 σ=4–9；
- 背景：标准集为浅灰渐变；复杂集额外叠加 9–16 个随机几何色块并模糊；
- 物体下方加入半透明椭圆阴影。

可复现性：

- 全局随机种子 `--seed 42`；
- 每张图使用由全局种子派生的独立随机源，避免图片重复；
- 每个划分生成前清理旧目录，生成后重新统计实际数量。

---

## 6. 特征与模型

### 6.1 特征（`features.py`）

- 图片统一缩放；
- HSV 颜色直方图：缩放到 128×128，H/S/V 分别 16/8/8 个 bin，共 32 维；
- 简化 HOG：64×64 灰度图，8×8 像素为 cell，9 个方向 bin，2×2 cell 为 block，共 1764 维；
- 合计 1796 维；
- 代码注释中明确写明是“简化 HOG”，不是 OpenCV / scikit-image 标准实现；
- 只依赖 numpy 与 Pillow，不依赖 OpenCV；
- 读取失败的图片返回 `None`，训练脚本会打印路径并跳过。

### 6.2 模型（`train_models.py`）

- SVM：RBF 核，`C=10`、`gamma="scale"`，用 `CalibratedClassifierCV` 做概率校准；
- 随机森林：200 棵树，其余参数使用默认值；
- 两个模型使用完全相同的特征、训练集和测试集；
- 固定随机种子 42；
- 不做网格搜索、交叉验证和消融实验；
- 运行前检查数据目录与类别子目录，缺失时给出中文错误提示。

---

## 7. 输出文件

`models/`：

| 文件 | 内容 |
|---|---|
| `svm.joblib` | SVM 模型 |
| `random_forest.joblib` | 随机森林模型 |
| `scaler.joblib` | 标准化器 |
| `class_names.json` | 类别顺序与中文名 |

`output/`：

| 文件 | 内容 |
|---|---|
| `metrics.csv` | 两个模型 × 两个测试集的指标汇总 |
| `metrics_svm.json` / `metrics_random_forest.json` | 详细指标、各类别指标与混淆矩阵 |
| `confusion_<model>_<split>.png` | 混淆矩阵图片 |
| `confusion_<model>_<split>.csv` | 混淆矩阵数值 |

---

## 8. 实验结果

以下数据为本机实际运行结果（Windows，Python 3.12，seed=42，每类 train 400 / test_clean 100 / test_hard 100），完整数据见 `output/metrics.csv`。

| 模型 | 测试集 | Accuracy | Macro Precision | Macro Recall | Macro F1 | 训练耗时 |
|---|---|---|---|---|---|---|
| SVM | test_clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 5.74 s |
| SVM | test_hard | 0.2500 | 0.0625 | 0.2500 | 0.1000 | 5.74 s |
| 随机森林 | test_clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.54 s |
| 随机森林 | test_hard | 0.3250 | 0.4542 | 0.3250 | 0.2972 | 0.54 s |

简要分析：

- 标准测试集上两个模型都是 1.0000，说明虚拟数据背景干净、类别颜色差异明显，任务过于简单；
- 复杂背景测试集上指标明显下降，SVM 把所有样本预测为“其他垃圾”，说明全局颜色直方图容易受背景颜色干扰；
- 随机森林在复杂背景下的宏平均 F1 为 0.2972，在本实验条件下高于 SVM，但整体仍然偏低，不能说明它对真实场景有效；
- 结论只针对本次虚拟数据实验，不声称某个模型在真实垃圾识别中一定更好。

---

## 9. 常见问题

**Q1：运行训练脚本提示找不到数据目录？**  
先运行 `python generate_dataset.py --seed 42`。

**Q2：Gradio 页面提示未找到模型？**  
先运行 `python train_models.py --seed 42`，确认 `models/` 下存在 `svm.joblib`、`random_forest.joblib` 和 `scaler.joblib`。

**Q3：第一次运行太慢？**  
先使用第 3.1 节的小样本命令验证流程，再生成完整数据。

**Q4：为什么标准集准确率是 100%？**  
因为虚拟图片的类别颜色差异明显、背景干净，任务本身很容易。该结果不代表真实场景性能。

**Q5：为什么复杂背景测试集准确率很低？**  
`test_hard` 加入了大量随机颜色块，全局 HSV 直方图会被背景主导。这是虚拟数据实验的合理现象，报告中已如实分析。
