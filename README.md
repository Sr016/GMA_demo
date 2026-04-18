# GMA Demo - Gradient-Magnitude Ablation 演示工具

该仓库为基于 https://github.com/zfx0216/GMA_Supplementary_Materials 项目的demo演示文件
纯Python实现的对抗样本消融工具，完整复现论文中的GMA方法。在保持对抗攻击成功率的前提下，最小化对抗扰动。

---

## 快速开始

### 环境配置

```bash
cd /Users/sr/Documents/Doc/Work/计设/GMA
conda create -n gma python=3.9 -y
conda activate gma
cd GMA_demo
pip install -r requirements.txt
python create_sample_images.py
python demo.py --image samples/test_pattern.jpg --show
```

### 运行Demo

```bash
# 生成测试图像
python create_sample_images.py

# 运行演示
python demo.py --image samples/test_pattern.jpg --show
```

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image` | **必填** | 输入图像路径 |
| `--model` | alexnet | 模型 (alexnet/vgg16/resnet50) |
| `--attack` | pgd | 攻击方法 (pgd/mifgsm/cw) |
| `--eps` | 8/255 | 扰动大小 |
| `--steps` | 40 | 迭代步数 |
| `--slope` | 0.03 | GMA斜率参数 |
| `--show` | False | 显示可视化窗口 |
| `--output` | results | 输出目录 |

## 常用命令

```bash
# 基础运行
python demo.py --image samples/test_pattern.jpg

# 使用真实图像（放入 samples/ 目录）
python demo.py --image samples/your_image.jpg --show

# 论文默认参数
python demo.py --image samples/test.jpg --slope 0.03

# 激进消融（更多消除高频噪声）
python demo.py --image samples/test.jpg --slope 0.0

# 保守消融（保护分类关键像素）
python demo.py --image samples/test.jpg --slope 0.5

# 增大扰动（更容易攻击成功）
python demo.py --image samples/test.jpg --eps 16/255 --steps 80

# 使用其他攻击
python demo.py --image samples/test.jpg --attack mifgsm
python demo.py --image samples/test.jpg --attack cw

# 使用前景掩码（红色区域=前景）
python demo.py --image test.jpg --object-mask mask.jpg
```

---

## 算法原理

GMA采用"梯度-频域联合排序"策略消融对抗扰动：

1. **梯度重要性** - 通过反向传播计算每个像素对分类的影响程度
2. **频域幅度** - 高通滤波后按幅度排序，识别高频噪声
3. **联合排序** - `k × 梯度 + (1-k) × 频域`，k默认0.03
4. **二分搜索** - 找到保持攻击成功的最小消融像素数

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
| `judge.exe` (二分搜索) | `gma_core.py: binary_search_ablation()` |
| PGD攻击 | `attacks/pgd.py` |
| 高通滤波 | `gma_core.py: high_pass_filter()` |
| 前景掩码 | `utils/helpers.py: generate_object_mask()` |

基于原始代码：
- `GMA/untarget ablation/GMA.py`
- `PGD/Li/untarget attack/attack.py`

---

## 输出结果

运行后在 `results/` 目录生成：

| 文件 | 说明 |
|------|------|
| `original.jpg` | 原始图像 |
| `adversarial.jpg` | 对抗样本 |
| `gma_optimized.jpg` | GMA优化后 |
| `comparison.png` | 三图对比（用于论文） |
| `metrics.json` | 量化指标 |

### 指标解读

```json
{
  "ssim_original_adv": 0.87,
  "ssim_original_opt": 0.99,
  "ssim_improvement": 0.12,
  "perturbed_pixels_adv": 45000,
  "perturbed_pixels_opt": 18000,
  "pixel_reduction": 60.0,
  "psnr_original_adv": 15.32,
  "psnr_original_opt": 21.45
}
```

**核心指标**：`pixel_reduction` > 30% 表示GMA有效消除了扰动

### 成功演示标准

- 对抗攻击成功（类别改变）
- GMA优化后仍能攻击成功
- `pixel_reduction` > 30%

---

## 项目结构

```
GMA_demo/
├── demo.py                     # 主程序入口
├── gma_core.py                 # GMA核心算法
├── attacks/                    # 对抗攻击方法
│   ├── pgd.py                # PGD
│   ├── mifgsm.py             # MI-FGSM
│   └── cw.py                 # C&W
├── models/
│   └── model_loader.py        # 模型加载
├── utils/
│   ├── visualization.py       # 可视化
│   └── helpers.py            # 辅助函数
├── samples/                   # 测试图像（需自备）
└── results/                   # 输出目录
```

---

## 故障排除

| 问题 | 解决方案 |
|------|----------|
| ModuleNotFoundError | `pip install -r requirements.txt` |
| 攻击不成功 | `--eps 16/255 --steps 80` |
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
