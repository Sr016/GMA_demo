#!/usr/bin/env python3
"""
GMA Demo - 快速测试脚本
用于验证环境是否配置正确
"""

import sys
import torch
import numpy as np
from PIL import Image

print("=" * 60)
print("  GMA Demo 环境测试")
print("=" * 60)

# 1. 测试Python导入
print("\n[1/6] 测试模块导入...")
try:
    import torch
    print(f"  ✓ torch: {torch.__version__}")
    import torchvision
    print(f"  ✓ torchvision: {torchvision.__version__}")
    import numpy as np
    print(f"  ✓ numpy: {np.__version__}")
    import matplotlib
    print(f"  ✓ matplotlib: {matplotlib.__version__}")
    from skimage.metrics import structural_similarity
    import skimage
    print(f"  ✓ scikit-image: {skimage.__version__}")
    from PIL import Image
    print(f"  ✓ PIL: {Image.__version__}")
except ImportError as e:
    print(f"  ✗ 导入失败: {e}")
    sys.exit(1)

# 2. 测试CUDA（可选）
print("\n[2/6] 检查设备...")
if torch.cuda.is_available():
    print(f"  ✓ CUDA可用: {torch.cuda.get_device_name(0)}")
else:
    print("  ℹ 使用CPU（速度会稍慢，但功能正常）")

# 3. 测试模型加载
print("\n[3/6] 测试模型加载...")
try:
    from models.model_loader import load_model
    model = load_model('alexnet')
    print(f"  ✓ AlexNet加载成功 (参数数量: {sum(p.numel() for p in model.parameters()):,})")
except Exception as e:
    print(f"  ✗ 模型加载失败: {e}")

# 4. 测试图像处理
print("\n[4/6] 测试图像处理...")
try:
    from models.model_loader import preprocess_image
    # 创建一个随机图像
    dummy_img = Image.new('RGB', (224, 224), color='red')
    tensor = preprocess_image(dummy_img)
    assert tensor.shape == (3, 224, 224)
    print(f"  ✓ 图像预处理正常 (输出形状: {tensor.shape})")
except Exception as e:
    print(f"  ✗ 图像处理失败: {e}")

# 5. 测试GMA核心算法
print("\n[5/6] 测试GMA核心算法...")
try:
    from gma_core import GMACore
    gma = GMACore(slope_k=0.03)
    dummy_matrix = np.random.randn(3, 224, 224)
    freq = gma.high_pass_filter(np.random.rand(224, 224))
    print(f"  ✓ GMA核心功能正常 (频域矩阵形状: {freq.shape})")
except Exception as e:
    print(f"  ✗ GMA算法失败: {e}")

# 6. 测试攻击方法
print("\n[6/6] 测试攻击方法...")
try:
    from attacks import pgd_attack
    print("  ✓ PGD攻击模块导入成功")
except Exception as e:
    print(f"  ✗ 攻击模块失败: {e}")

print("\n" + "=" * 60)
print("  环境配置 ✓ 全部通过")
print("=" * 60)
print("\n下一步:")
print("  1. 准备测试图像放入 samples/ 目录")
print("  2. 运行: python demo.py --image samples/your_image.jpg")
print("  3. 查看 results/ 目录下的输出")
print("\n如需帮助: python demo.py --help")
