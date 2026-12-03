# 基于机器学习与迁移学习的垃圾分类识别与投放提示系统

《人工智能技术》期末项目  
姓名：曹一文　专业：计算机科学与技术　班级：24计算机科学与技术本3　学号：24210816266　指导教师：董宁

本项目实现并比较三种算法：

1. **SVM（RBF 核）**：使用手工特征；
2. **随机森林**：使用与 SVM 完全相同的手工特征；
3. **MobileNetV2 迁移学习**：使用 ImageNet 预训练权重、训练集数据增强和分阶段微调。

三种模型使用同一套四分类定义、同一份训练/验证/测试划分，并分别在标准测试集 `test_clean` 与复杂背景测试集 `test_hard` 上评估。

---

## 1. 重要数据声明（请先阅读）

- 本项目**没有真实垃圾照片**。所有图片由 `generate_dataset.py` **程序化合成**，只是虚拟示意图。
- 合成依据：每类使用不同的主色调、物体形状与背景风格（见第 5 节），并加入旋转、缩放、位置、亮度、对比度、模糊和噪声等随机化。
- `test_hard` 是在 `test_clean` 基础上加入**多色块复杂背景**的合成压力测试集，**不是真实场景测试集**。
- 因此，**虚拟数据上的 Accuracy / F1 不能证明模型在真实垃圾图片上的准确率**，只能用于课程中的算法实现与对比练习。
- 垃圾分类规则受当地法规、物品材质与污染状态影响，本系统只提供辅助提示，不能替代当地分类规定。
- 报告与答辩中的所有指标均来自本仓库脚本的真实运行输出，不使用任何编造数据。

类别顺序在 `generate_dataset.py`、`features.py`、训练脚本和 `app.py` 中统一为：

| 索引 | 目录名 | 中文名 |
|---|---|---|
| 0 | recyclable | 可回收物 |
| 1 | kitchen | 厨余垃圾 |
| 2 | hazardous | 有害垃圾 |
| 3 | other | 其他垃圾 |

---

## 2. 运行环境与 TensorFlow 方案

### 2.1 本项目实际检查结果

| 项目 | 结果 |
|---|---|
| 操作系统 | Windows（本机） |
| Python | 3.12.2 |
| 显卡 | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB |
| 显卡驱动 | 560.92（驱动层 CUDA 12.6） |
| TensorFlow | 2.20.0（Windows 原生 CPU 版） |
| GPU 可用性 | `tf.config.list_physical_devices('GPU')` 返回空列表，**TensorFlow 未使用 GPU** |

原因：从 TensorFlow 2.11 起，**Windows 原生版本不再支持 NVIDIA GPU 训练**，`pip install tensorflow` 在 Windows 上安装的是 CPU 版本；GPU 版需要 WSL2 或 Linux。因此本项目在 Windows 原生环境下使用 CPU 训练 CNN，没有手工安装任何 CUDA/cuDNN。

### 2.2 环境诊断

```powershell
# Python 与依赖
python --version
python -m pip --version

# 显卡驱动
nvidia-smi

# TensorFlow 版本与 GPU 设备
python -c "import tensorflow as tf; print('TF', tf.__version__); print('GPU', tf.config.list_physical_devices('GPU'))"

# 本仓库提供的诊断脚本（推荐）
python check_env.py
```

`check_env.py` 会输出 Python、平台、主要依赖版本、TensorFlow 版本、是否使用 CUDA 构建、GPU 设备列表，以及数据/模型目录状态。

### 2.3 想用 GPU 训练 CNN（可选，WSL2 方案）

Windows 原生环境无法让新版 TensorFlow 使用 NVIDIA GPU，推荐 WSL2：

```powershell
wsl --install -d Ubuntu-22.04
# 安装完成后进入 Ubuntu
wsl
```

在 WSL2 的 Ubuntu 中：

```bash
sudo apt update && sudo apt install -y python3.12-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install "tensorflow[and-cuda]==2.20.0"
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

说明：

- 该命令会自动安装与 TensorFlow 匹配的 NVIDIA CUDA/cuDNN 运行库，**不需要手工安装 CUDA Toolkit**；
- 需要 Windows 端 NVIDIA 驱动支持 WSL（本项目 560.92 驱动满足要求）；
- WSL2 中可复用本仓库代码，数据集路径按 WSL 挂载路径调整，例如 `/mnt/d/py/py2/garbage_project/dataset`。

### 2.4 只用 CPU（本项目默认）

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` 中的版本均在本机实际安装并验证过（TensorFlow 2.20.0 / Keras 3.15.1 / NumPy 2.5.3 / scikit-learn 1.9.1 等）。

---

## 3. 快速开始

### 3.1 安装依赖

```powershell
cd d:\py\py2\garbage_project
python -m pip install -r requirements.txt
```

### 3.2 生成数据集（默认规模）

```powershell
python generate_dataset.py --seed 42
```

默认每类数量：train 400、val 60、test_clean 100、test_hard 100，总计 2640 张，图片边长 224。

可自定义数量（例如机器较慢时）：

```powershell
python generate_dataset.py --train 200 --val 40 --test-clean 60 --test-hard 60 --seed 42
```

> 默认值与实际使用数量会写入 `dataset/dataset_counts.csv`，报告中也记录实际数量。若自定义数量，请在报告中同步说明。

### 3.3 快速冒烟测试（最小样本，验证代码可运行）

```powershell
python generate_dataset.py --quick --out dataset_smoke --seed 42
python train_baseline.py --dataset dataset_smoke --models models_smoke --output output_smoke --seed 42
```

`--quick` 等价于每类 train=12、val=4、test_clean=4、test_hard=4。冒烟测试结果**不代表正式实验结论**，仅验证流程。

### 3.4 正式训练

```powershell
# 1) 传统模型：SVM + 随机森林（调参只用验证集）
python train_baseline.py --seed 42

# 2) CNN：MobileNetV2 迁移学习（CPU 可运行，耗时较长）
python train_cnn.py --seed 42

# 3) 汇总三模型比较表与比较图
python compare_models.py

# 4) 启动演示界面
streamlit run app.py
```

CNN 常用参数：

```powershell
python train_cnn.py --img-size 160 --batch-size 32 --stage1-epochs 8 --stage2-epochs 4 --unfreeze-layers 30
```

若只想训练分类头、不做微调：

```powershell
python train_cnn.py --no-finetune
```

> 首次运行 CNN 会下载 MobileNetV2 ImageNet 权重（约 14 MB），需要网络。若下载失败，脚本会给出明确错误提示；不会静默改用随机权重。`--weights none` 仅用于无网络调试，其结果不属于迁移学习。

### 3.5 重新生成数据

`generate_dataset.py` 会在生成前删除对应 split 的旧目录，避免旧文件残留导致数量统计不准确。重新生成后建议清空 `output/cache/`（特征缓存带有文件修改时间与大小校验，一般会自动失效）。

---

## 4. 项目结构

```
garbage_project/
  generate_dataset.py     # 虚拟数据集生成器
  features.py             # HSV 直方图 + 简化 HOG 特征
  train_baseline.py       # SVM / 随机森林训练与评估
  train_cnn.py            # MobileNetV2 迁移学习
  compare_models.py       # 统一比较表与比较图
  app.py                  # Streamlit 演示界面
  check_env.py            # 环境诊断
  utils.py                # 公共工具（指标、绘图、环境信息）
  requirements.txt
  README.md
  .gitignore
  report/
    项目报告.md
    答辩PPT大纲.md
  dataset/                # 运行 generate_dataset.py 后生成（默认不提交）
    train/<类别>/
    val/<类别>/
    test_clean/<类别>/
    test_hard/<类别>/
    dataset_counts.csv
  models/                 # 运行训练脚本后生成（默认不提交）
  output/                 # 指标、图表、预测明细、缓存（默认不提交）
```

---

## 5. 虚拟数据生成规则

`generate_dataset.py` 为四个类别分别设计了物体原型与配色：

| 类别 | 物体原型 | 主色调 |
|---|---|---|
| recyclable | 饮料瓶、易拉罐、纸盒/纸张 | 蓝、青、银灰 |
| kitchen | 香蕉皮、果核、菜叶 | 绿、黄、棕 |
| hazardous | 电池、药品瓶、灯管/温度计 | 红、橙、深红 |
| other | 揉皱纸团、陶瓷碎片、烟头 | 灰、米色、棕灰 |

随机化因素：

- 每类随机选择物体子类型；
- RGB 主色在 ±22 范围内扰动；
- 旋转：clean 为 ±30°，hard 为 ±65°；
- 缩放：目标尺寸为画布的 52%–76%；
- 位置抖动：clean 5%，hard 10%；
- 亮度/对比度各 0.88–1.12；
- 35% 概率轻微高斯模糊；
- 高斯噪声：clean σ=2–5，hard σ=4–9；
- 背景：clean 为浅灰渐变纹理；hard 额外叠加 9–16 个随机几何色块并模糊；
- 物体下方加入半透明椭圆阴影。

可复现性设计：

- 全局参数 `--seed 42`；
- 每张图使用由全局种子派生的 Python `random.Random(img_seed)`；
- NumPy 使用独立派生的 `np.random.default_rng(img_seed + 5000)`；
- Python 与 NumPy 随机源相互独立，不使用同一个全局 RNG；
- 每个 split 生成前删除旧目录；
- 生成结束后重新统计每个 split/类别的实际图片数，写入 `dataset/dataset_counts.csv` 并打印。

### 5.1 对图片合成逻辑的检查与修复点

原始需求中提到的生成脚本未出现在工作目录，本实现按同等设计重新实现，并重点处理了以下易错点：

1. **透明图层**：物体绘制在 RGBA 透明层上，使用 `alpha_composite` 合成，避免透明区域被当成黑色；
2. **旋转裁切**：先 `rotate(expand=True)` 再缩放到目标尺寸，避免旋转后边角被画布裁掉；
3. **边界裁切**：贴图前计算裁剪/偏移范围，保证物体完整落在画布内；
4. **噪声类型**：噪声在 float32 上叠加后再 clip 到 0–255，避免 uint8 溢出；
5. **随机数复用**：每张图使用独立派生种子，避免同一随机序列导致图片重复；
6. **旧文件残留**：每个 split 生成前清理目录，并在最后重新计数；
7. **类别平衡**：四类在每个 split 中数量一致，标签顺序固定。

### 5.2 手工特征的检查与修复点

1. 固定特征维度：HSV 32 维 + 简化 HOG 1764 维 = **1796 维**，运行前断言校验；
2. HOG 只使用完整 cell（64×64，8×8 cell），2×2 block、stride=1，block 数 7×7，不存在越界；
3. 特征缓存使用“版本号 + 路径 + 修改时间 + 文件大小”校验，避免使用过期缓存；
4. 使用 `np.fromfile + cv2.imdecode` 读取图片，兼容 Windows 中文路径；
5. 损坏图片返回 None，批量提取时标记为无效并在训练前剔除，同时打印具体路径；
6. 特征函数只依赖 BGR ndarray，训练与 Streamlit 推理复用同一实现；
7. 注释中明确写明是“简化 HOG”，不是 OpenCV/skimage 标准实现。

---

## 6. 实验设计

### 6.1 数据划分

| split | 用途 | 是否参与调参 |
|---|---|---|
| train | 训练模型 | 是 |
| val | 选择超参数与置信度阈值 | 是 |
| test_clean | 最终评估 | **否** |
| test_hard | 最终评估（复杂背景压力测试） | **否** |

`test_clean` / `test_hard` 只在训练完成后评估一次，不参与任何调参或阈值选择。

### 6.2 传统模型

- 特征：HSV 三通道直方图 + 简化 HOG，StandardScaler 标准化；
- SVM：RBF 核，网格搜索 `C ∈ {1, 10, 100}`、`gamma ∈ {scale, 0.01}`；
- 随机森林：`n_estimators ∈ {200, 400}`、`max_depth ∈ {None, 20}`；
- 选择依据：验证集 Macro F1（并列时看 Accuracy）；
- 概率输出：SVM 使用 `CalibratedClassifierCV`（scikit-learn 1.9 已弃用 `SVC(probability=True)`），随机森林使用 `predict_proba`。

### 6.3 CNN

- 主干：MobileNetV2，`include_top=False`，ImageNet 预训练；
- 预处理：`keras.applications.mobilenet_v2.preprocess_input`（[-1, 1]），不使用简单 [0,1] 归一化；
- 输入尺寸：默认 160×160（CPU 友好）；
- 阶段一：冻结主干，训练 GAP + Dropout + Dense 分类头，Adam 1e-3；
- 阶段二：解冻末尾 30 层，BatchNorm 层保持冻结，Adam 1e-5；
- 回调：EarlyStopping、ModelCheckpoint、ReduceLROnPlateau；
- 增强：RandomFlip / RandomRotation / RandomZoom / RandomContrast，**仅训练集**；验证集和测试集不增强。

### 6.4 评价指标

- Accuracy；
- Macro Precision / Recall / F1（四类等权，标签顺序固定）；
- 混淆矩阵；
- CNN 额外输出 Top-1 / Top-3 准确率；
- 训练耗时、单张推理耗时；
- 误分类案例与类别混淆分析。

---

## 7. 输出文件说明

运行后 `output/` 下会生成：

| 文件 | 内容 |
|---|---|
| `metrics_svm.json` / `metrics_random_forest.json` / `metrics_mobilenetv2.json` | 每个模型的完整指标、参数、阈值、耗时、环境信息 |
| `comparison_metrics.csv` | 三模型 × 两个测试集的统一指标表 |
| `comparison_macro_f1.png` / `comparison_accuracy.png` | 三模型对比柱状图 |
| `comparison_inference_time.png` | 推理耗时对比（对数坐标） |
| `confusion_<model>_<split>.png/csv` | 混淆矩阵 |
| `predictions_<model>_<split>.csv` | 逐张预测明细（真实/预测/置信度/各类概率） |
| `misclassified_<model>_<split>.png` | 误分类案例图 |
| `search_svm.csv` / `search_random_forest.csv` | 验证集网格搜索记录 |
| `cnn_training_history.csv` / `cnn_training_curves.png` | CNN 训练/验证准确率与损失曲线 |
| `cache/features_*.npz` | 特征缓存（可删除，会自动重建） |

模型输出：

| 文件 | 内容 |
|---|---|
| `models/svm.joblib` / `models/random_forest.joblib` | 传统模型 |
| `models/scaler.joblib` | 标准化器 + 特征版本元数据 |
| `models/mobilenetv2.keras` | CNN 最终模型 |
| `models/class_names.json` | 全局类别顺序（供 app 校验） |
| `models/*_meta.json` | 各模型元数据与验证集阈值 |
| `models/thresholds.json` | 低置信度人工复核阈值 |

---

## 8. 置信度阈值与人工复核

阈值只在**验证集**上选择：取验证集中预测正确样本置信度的第 10 百分位，并截断到 `[0.40, 0.90]`。当上传图片的预测置信度低于该阈值时，界面提示“建议人工复核”。该规则不使用测试集。

---

## 9. 实验结果

> 本节数据来自本机实际运行，运行配置：seed=42，数据规模 400/60/100/100，CNN 输入 160×160、CPU 训练。
> 完整指标见 `output/comparison_metrics.csv` 与 `output/metrics_*.json`。

| 模型 | 测试集 | Accuracy | Macro P | Macro R | Macro F1 | Top-3 | 训练耗时 | 推理(ms/张) |
|---|---|---|---|---|---|---|---|---|
| SVM (RBF) | test_clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — | 7.79 s | 3.07 |
| SVM (RBF) | test_hard | 0.2500 | 0.0625 | 0.2500 | 0.1000 | — | 7.79 s | 3.15 |
| 随机森林 | test_clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | — | 0.64 s | 0.20 |
| 随机森林 | test_hard | 0.3325 | 0.4445 | 0.3325 | 0.3242 | — | 0.64 s | 0.13 |
| MobileNetV2 | test_clean | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 84.91 s | 4.28 |
| MobileNetV2 | test_hard | 0.7300 | 0.7574 | 0.7300 | 0.7326 | 0.9800 | 84.91 s | 4.61 |

CNN 实际训练配置：输入 160×160、批大小 32、阶段一最多 6 轮（第 5 轮早停，最优第 2 轮）、阶段二最多 3 轮（最优第 1 轮），CPU 总耗时 84.91 秒。

> 表中传统模型训练耗时为最优配置的最终拟合时间；验证集网格搜索总耗时 SVM 为 54.0 秒、随机森林为 4.2 秒（见 `output/search_*.csv`）。

主要结论：

- 标准测试集上三种模型均为 100%，说明合成数据在干净背景下过于容易，区分度不足；
- 复杂背景测试集上 MobileNetV2 的 Macro F1（0.7326）显著高于随机森林（0.3242）与 SVM（0.1000）；
- SVM 在复杂背景上退化为全部预测“其他垃圾”，暴露全局颜色直方图对背景污染的敏感性；
- CNN 的 Top-3 达 0.9800，多数错误仍将真实类别排在前三，适合配合人工复核；
- 阈值在复杂背景上会大量触发复核提示，说明阈值依赖验证集分布，数据漂移时需重新校准。

相关图表：`comparison_macro_f1.png`、`comparison_accuracy.png`、`cnn_training_curves.png`、`misclassified_*_test_hard.png`。

运行注意事项：

- Windows 原生 TensorFlow 为 CPU 版，CNN 训练耗时明显高于传统模型；
- 若未完成 CNN 训练，`compare_models.py` 会自动跳过缺失模型并给出提示，SVM 与随机森林可独立运行；
- 所有数值以实际输出文件为准，报告与 PPT 中引用同一份 CSV。

---

## 10. 演示界面

```powershell
streamlit run app.py
```

功能：

- 上传 jpg/jpeg/png；
- 选择 SVM / 随机森林 / MobileNetV2；
- 显示预测类别、置信度与 Top-3 概率；
- 显示投放建议；
- 置信度低于验证集阈值时提示“建议人工复核”；
- 模型文件缺失、图片损坏、类别顺序或特征版本不一致时给出明确错误提示；
- 页面内声明虚拟数据与使用边界。

建议演示图片：`dataset/test_clean/` 下任意图片；也可用 `dataset/test_hard/` 展示复杂背景下的性能下降。

---

## 11. 已知局限

1. 虚拟合成图片与真实垃圾照片存在明显域差异，实验指标不能外推到真实场景；
2. `test_hard` 只是合成复杂背景，不包含真实遮挡、光照变化、拍摄角度与污渍；
3. 传统模型依赖颜色直方图，背景颜色变化会显著影响性能；
4. CNN 在 CPU 上训练轮数有限，未做大规模超参数搜索；
5. 四分类无法覆盖实际垃圾分类的细粒度规则，投放提示仅供参考；
6. 置信度阈值基于虚拟验证集，迁移到真实数据前需要重新校准。

---

## 12. 常见问题

**Q1：运行 `train_cnn.py` 报 `No module named 'tensorflow'`？**  
执行 `python -m pip install -r requirements.txt`。Windows 原生环境安装的是 CPU 版。

**Q2：有 NVIDIA 显卡但 `tf.config.list_physical_devices('GPU')` 为空？**  
Windows 原生 TensorFlow 自 2.11 起不支持 GPU，需使用 WSL2（见 2.3 节）或 Linux。

**Q3：CNN 训练太久？**  
减小 `--img-size`、`--stage1-epochs`、`--stage2-epochs`，或先用 `--no-finetune` 只训练分类头。也可先用 `--quick` 数据验证流程。

**Q4：`compare_models.py` 只显示两个模型？**  
说明 `output/metrics_mobilenetv2.json` 不存在，CNN 尚未训练完成。脚本会跳过并在终端提示。

**Q5：Streamlit 报特征版本不一致？**  
修改过 `features.py` 后需要重新运行 `train_baseline.py`，旧模型与旧标准化器不再匹配。

**Q6：图片读取失败？**  
脚本会打印无法读取的具体路径并从训练集中剔除；请检查文件是否损坏。
