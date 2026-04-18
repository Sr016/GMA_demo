# GMA Demo - Gradient-Magnitude Ablation 演示工具

该仓库为基于 https://github.com/zfx0216/GMA_Supplementary_Materials 项目的demo演示文件
纯Python实现的对抗样本消融工具，完整复现论文中的GMA方法。在保持对抗攻击成功率的前提下，最小化对抗扰动。

---

## 快速开始

### 环境配置

```bash
# 克隆仓库
git clone https://github.com/Sr016/GMA_demo.git
cd GMA_demo

# 创建并激活环境
conda create -n gma python=3.9 -y
conda activate gma

# 安装依赖
pip install -r requirements.txt

# 生成测试图像并运行
python create_sample_images.py
python demo.py --image samples/1.png
```

### 运行Demo

```bash
# 生成测试图像
python create_sample_images.py

# 多攻击方式对比（默认 PGD, MI-FGSM, C&W）
python demo.py --image samples/1.png

# 单攻击方式
python demo.py --image samples/1.png --attacks pgd
```

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image` | **必填** | 输入图像路径 |
| `--model` | alexnet | 模型 (alexnet/vgg16/resnet50) |
| `--attacks` | pgd mifgsm cw | 攻击方法列表 (pgd/mifgsm/cw) |
| `--eps` | 0.1401 | 扰动大小 (8/255*(2.4285+2.0357)) |
| `--steps` | 200 | 迭代步数 |
| `--slope` | 0.03 | GMA斜率参数 |
| `--show` | False | 显示可视化窗口 |
| `--output` | results | 输出目录 |

## 常用命令

```bash
# 多攻击方式对比（默认三种）
python demo.py --image samples/1.png --attacks pgd mifgsm cw

# 只对比 PGD 和 C&W
python demo.py --image samples/1.png --attacks pgd cw

# 单攻击方式
python demo.py --image samples/1.png --attacks pgd

# 使用真实图像
python demo.py --image samples/your_image.jpg --show

# 论文默认参数
python demo.py --image samples/1.png --slope 0.03 --steps 200

# 激进消融（更多消除高频噪声）
python demo.py --image samples/1.png --slope 0.0

# 保守消融（保护分类关键像素）
python demo.py --image samples/1.png --slope 0.5

# 增大扰动（更容易攻击成功）
python demo.py --image samples/1.png --eps 0.2 --steps 300

# 使用其他攻击
python demo.py --image samples/1.png --attacks mifgsm
python demo.py --image samples/1.png --attacks cw
```

---

## 算法原理

GMA采用"梯度-频域联合排序"策略消融对抗扰动：

1. **梯度重要性** - 通过反向传播计算每个像素对分类的影响程度
2. **频域幅度** - 高通滤波后按幅度排序，识别高频噪声
3. **联合排序** - `k × 梯度 + (1-k) × 频域`，k默认0.03
4. **二分搜索** - 找到保持攻击成功的最大消融像素数

### slope参数影响

| 值 | 策略 | 适用场景 |
|----|------|----------|
| 0.0 | 仅频域 | 追求视觉效果 |
| 0.03 | 论文默认值 | 平衡效果 |
| 0.5 | 侧重梯度 | 追求稳定性 |
| 1.0 | 仅梯度 | 保守消融 |

---

## 与论文的对应关系

| 论文组件 | Demo实现 |
|---------|----------|
| `order.exe` (联合排序) | `gma_core.py: combined_ranking()` |
| `judge.exe` (二分搜索) | `gma_core.py: ablation()` |
| PGD攻击 | `attacks/pgd.py` |
| MI-FGSM攻击 | `attacks/mifgsm.py` |
| C&W攻击 | `attacks/cw.py` |
| 高通滤波 | `gma_core.py: high_pass_filter()` |
| 前景掩码 | `utils/helpers.py: generate_object_mask()` |

基于原始代码：
- `GMA/untarget ablation/GMA.py`
- `PGD/Li/untarget attack/attack.py`
- `MI-FGSM/untarget attack/MIFGSM.py`
- `C&W/Li/untarget attack/CW.py`

---

## 输出结果

运行后在 `results/` 目录生成：

| 文件 | 说明 |
|------|------|
| `original.jpg` | 原始图像 |
| `comparison.png` | **多攻击对比图**（含PGD/MI-FGSM/C&W） |
| `metrics.json` | 量化指标（数组形式） |

### 对比图说明

`comparison.png` 包含每种攻击的4列对比：
1. **Original** - 原始图像及类别
2. **XXX Attack** - 对抗样本及SSIM/PSNR指标
3. **GMA Optimized** - 消融后图像及攻击状态
4. **Difference Map** - 被消除的像素（白色区域）

### 指标解读

```json
[
  {
    "attack": "pgd",
    "original_class": 40,
    "adversarial_class": 111,
    "gma_class": 31,
    "attack_works": true,
    "ssim_before": 0.4981,
    "ssim_after": 0.9418,
    "ssim_improvement": 0.4437,
    "psnr_before": 12.49,
    "psnr_after": 34.42,
    "psnr_improvement": 21.93,
    "pixels_removed": 148089,
    "pixel_reduction_rate": 95.2
  },
  ...
]
```

**核心指标**：`pixel_reduction_rate` > 30% 表示GMA有效消除了扰动

### 成功演示标准

- 对抗攻击成功（类别改变）
- GMA优化后仍能攻击成功
- `pixel_reduction_rate` > 30%

---

## 项目结构

```
GMA_demo/
├── demo.py                     # 主程序入口（多攻击对比）
├── gma_core.py                 # GMA核心算法
├── attacks/                    # 对抗攻击方法
│   ├── pgd.py                # PGD攻击（含con_transform）
│   ├── mifgsm.py              # MI-FGSM攻击（含动量）
│   └── cw.py                 # C&W攻击
├── models/
│   └── model_loader.py        # 模型加载
├── utils/
│   ├── visualization.py        # 可视化（含多攻击对比）
│   └── helpers.py            # 辅助函数
├── samples/                   # 测试图像
└── results/                   # 输出目录
```

---

## 故障排除

| 问题 | 解决方案 |
|------|----------|
| ModuleNotFoundError | `pip install -r requirements.txt` |
| 攻击不成功 | `--steps 300` 增加迭代次数 |
| CUDA内存不足 | `export CUDA_VISIBLE_DEVICES=""` |
| 图像无法打开 | 转换为JPG格式 |

---

## 测试环境

```bash
python test_env.py
```

---

## 环境要求

- Python 3.9+
- PyTorch 1.9+
- 无需GPU（自动使用CPU）

---

*详细文档：运行 `python demo.py --help` 查看所有参数*
