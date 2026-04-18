#!/usr/bin/env python3
"""
生成一个简单的测试图像（彩色图案）
用于快速验证GMA Demo
"""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
from pathlib import Path

# 获取当前脚本所在目录
script_dir = Path(__file__).parent
samples_dir = script_dir / "samples"
samples_dir.mkdir(exist_ok=True)

# 创建一个224×224的图像
img = Image.new('RGB', (224, 224), color=(200, 200, 200))
draw = ImageDraw.Draw(img)

# 绘制一个简单的几何图案
draw.ellipse([50, 50, 174, 174], fill=(255, 100, 100), outline=(0, 0, 0), width=3)
draw.rectangle([60, 60, 164, 164], fill=(100, 255, 100), outline=(0, 0, 0), width=2)

# 添加文字
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
except:
    font = ImageFont.load_default()

draw.text((70, 100), "GMA Demo", fill=(0, 0, 0), font=font)

# 保存
img.save(samples_dir / "test_pattern.jpg")
print(f"✓ 示例图像已生成: {samples_dir / 'test_pattern.jpg'}")

# 也可以创建一个纯色图像
img2 = Image.new('RGB', (224, 224), color=(128, 128, 255))
img2.save(samples_dir / "blue_square.jpg")
print(f"✓ 示例图像已生成: {samples_dir / 'blue_square.jpg'}")
