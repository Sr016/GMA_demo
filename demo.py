#!/usr/bin/env python3
"""
GMA (Gradient-Magnitude Ablation) Demo
演示GMA如何在不降低攻击成功率的前提下减少扰动

使用示例:
    python demo.py --image samples/cat.jpg --model alexnet
    python demo.py --image samples/dog.jpg --attack pgd --slope 0.03
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from PIL import Image

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from attacks import pgd_attack
from models.model_loader import load_model, preprocess_image, load_image, predict
from gma_core import GMACore
from utils.visualization import show_comparison, save_comparison_grid
from utils.helpers import compute_all_metrics, generate_object_mask


def parse_args():
    parser = argparse.ArgumentParser(description='GMA Demo - Gradient-Magnitude Ablation')
    parser.add_argument('--image', type=str, required=True,
                       help='输入图像路径')
    parser.add_argument('--model', type=str, default='alexnet',
                       help='模型名称 (alexnet/vgg16/resnet50)')
    parser.add_argument('--weights', type=str, default=None,
                       help='模型权重路径 (可选)')
    parser.add_argument('--attack', type=str, default='pgd',
                       choices=['pgd', 'mifgsm', 'cw'],
                       help='攻击方法')
    parser.add_argument('--eps', type=float, default=16/255,
                       help='最大扰动范围 (默认 16/255)')
    parser.add_argument('--steps', type=int, default=40,
                       help='攻击迭代步数')
    parser.add_argument('--slope', type=float, default=0.03,
                       help='GMA斜率参数 (0~1)')
    parser.add_argument('--object-mask', type=str, default=None,
                       help='前景掩码路径 (可选)')
    parser.add_argument('--adversarial', type=str, default=None,
                       help='预先生成的对抗样本路径 (可选)')
    parser.add_argument('--skip-attack', action='store_true',
                       help='跳过攻击，使用预生成的对抗样本')
    parser.add_argument('--output', type=str, default='results',
                       help='输出目录')
    parser.add_argument('--show', action='store_true',
                       help='显示可视化结果')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  GMA Demo - Gradient-Magnitude Ablation")
    print("=" * 60)

    # 检查输入文件
    if not os.path.exists(args.image):
        print(f"✗ 图像文件不存在: {args.image}")
        return

    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  ✓ 设备: {device}")

    # 1. 加载模型
    print("\n[1/6] 加载模型...")
    model = load_model(model_name=args.model, weights_path=args.weights)
    model = model.to(device)

    # 2. 加载并预处理图像
    print("[2/6] 加载图像...")
    img_pil = load_image(args.image)
    img_tensor = preprocess_image(img_pil)
    img_np = np.array(img_pil.resize((224, 224)))

    # 3. 原始图像预测
    print("[3/6] 原始图像预测...")
    orig_class, orig_conf = predict(model, img_tensor)
    print(f"  ✓ 原始类别: {orig_class}, 置信度: {orig_conf:.4f}")

    # 4. 生成对抗样本
    print(f"[4/6] 使用 {args.attack.upper()} 生成对抗样本...")
    start_time = time.time()

    if args.adversarial and os.path.exists(args.adversarial):
        # 加载预先生成的对抗样本
        print(f"  加载预先生成的对抗样本: {args.adversarial}")
        adv_pil = load_image(args.adversarial)
        adv_tensor = preprocess_image(adv_pil)
        adv_time = 0
    elif args.attack == 'pgd':
        # PGD 攻击 - 尝试多次以获得有效攻击
        print(f"  尝试 PGD 攻击 (最多 5 次)...")
        best_adv = None
        best_diff = -1

        for attempt in range(5):
            attempt_seed = 42 + attempt * 100
            test_adv = pgd_attack(
                model=model,
                image=img_tensor,
                label=orig_class,
                eps=args.eps,
                alpha=2/255,
                steps=args.steps,
                targeted=False,
                random_init=True,
                seed=attempt_seed
            )
            test_class, _ = predict(model, test_adv)
            if test_class != orig_class:
                print(f"  ✓ 第 {attempt+1} 次尝试成功! (类别 {orig_class} -> {test_class})")
                adv_tensor = test_adv
                break
            else:
                diff = torch.sum(torch.abs(test_adv - img_tensor)).item()
                if diff > best_diff:
                    best_diff = diff
                    best_adv = test_adv
                print(f"    第 {attempt+1} 次失败，尝试其他种子...")
        else:
            print(f"  ⚠ 所有尝试失败，使用扰动最大的结果")
            adv_tensor = best_adv if best_adv is not None else test_adv

        print(f"  调试: img_tensor范围 [{img_tensor.min():.3f}, {img_tensor.max():.3f}]")
        print(f"  调试: adv_tensor范围 [{adv_tensor.min():.3f}, {adv_tensor.max():.3f}]")
        adv_time = time.time() - start_time
    elif args.attack == 'mifgsm':
        from attacks import mifgsm_attack
        adv_tensor = mifgsm_attack(model, img_tensor, orig_class,
                                   eps=args.eps, steps=args.steps)
        adv_time = time.time() - start_time
    elif args.attack == 'cw':
        from attacks import cw_attack
        adv_tensor = cw_attack(model, img_tensor, orig_class,
                               iterations=min(args.steps, 50))
        adv_time = time.time() - start_time

    adv_time = time.time() - start_time
    # 正确转换：反标准化 + 裁剪
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    adv_np_raw = (adv_tensor * std + mean).permute(1, 2, 0).cpu().numpy()
    adv_np = (np.clip(adv_np_raw, 0, 1) * 255).astype(np.uint8)
    print(f"  调试: adv_np原始范围 [{adv_np_raw.min():.3f}, {adv_np_raw.max():.3f}], 裁剪后 [{adv_np.min()}, {adv_np.max()}]")

    # 对抗样本预测
    adv_class, adv_conf = predict(model, adv_tensor)
    print(f"  ✓ 对抗样本类别: {adv_class}, 置信度: {adv_conf:.4f}")
    print(f"  ✓ 攻击耗时: {adv_time:.2f}s")

    # 检查攻击是否成功
    if adv_class == orig_class:
        print(f"  ⚠ 警告: PGD攻击未能改变类别 ({orig_class} -> {adv_class})")
        print(f"    建议: 尝试增加 --eps 参数或更换图像")

    # 5. GMA消融
    print(f"[5/6] GMA消融 (斜率={args.slope})...")
    start_time = time.time()

    gma = GMACore(slope_k=args.slope)

    # 加载前景掩码（如果有）
    object_mask = None
    if args.object_mask and os.path.exists(args.object_mask):
        object_mask = generate_object_mask(args.object_mask)
        print(f"  ✓ 已加载前景掩码")

    # 预测函数 - 使用与加载图像相同的预处理方式
    def predict_func(img_np):
        # 将 numpy 转回 PIL Image 以使用相同的预处理流程
        img_pil = Image.fromarray(img_np.astype(np.uint8))
        img_tensor = preprocess_image(img_pil)
        result = predict(model, img_tensor)[0]
        # 调试：打印预测时的张量范围
        print(f"  [DEBUG predict_func] 输入范围: [{img_np.min()}, {img_np.max()}], 预测类别: {result}")
        return result

    optimized, stats = gma.ablation(
        adversarial_sample=adv_np,
        original_image=img_np,
        adversarial_class=adv_class,
        model=model,
        predict_func=predict_func,
        original_class=orig_class,
        object_mask=object_mask
    )

    gma_time = time.time() - start_time
    print(f"  ✓ 消融耗时: {gma_time:.2f}s")
    print(f"  ✓ 迭代次数: {stats['iterations']}")
    print(f"  ✓ 最小有效像素: {stats['min_pixels']}")

    # 6. 计算指标
    print("[6/6] 计算指标...")

    # 调试：直接比较adv_np和optimized
    diff = np.abs(adv_np.astype(float) - optimized.astype(float))
    changed_pixels = np.sum(diff > 0)
    print(f"  调试: adv_np与optimized差异像素数 (任意通道): {changed_pixels}")

    metrics = compute_all_metrics(img_np, adv_np, optimized)

    # 验证攻击仍然有效
    opt_class = predict_func(optimized)
    print(f"  调试: GMA优化后类别={opt_class}, 原始类别={orig_class}")

    # 也直接用张量验证
    opt_tensor = torch.from_numpy(optimized / 255.0).permute(2, 0, 1).float()
    opt_tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(opt_tensor)
    opt_class_direct, _ = predict(model, opt_tensor)
    print(f"  调试: 直接验证优化后类别={opt_class_direct}")

    attack_still_works = (opt_class != orig_class)

    print("\n" + "=" * 60)
    print("  结果摘要")
    print("=" * 60)
    print(f"  原始类别:     {orig_class}")
    print(f"  对抗类别:     {adv_class}")
    print(f"  优化后类别:   {opt_class} {'✓ 攻击仍有效' if attack_still_works else '✗ 攻击失败'}")
    print("-" * 60)
    print(f"  SSIM提升:     {metrics['ssim_improvement']:.4f}")
    print(f"  对抗像素数:   {metrics['perturbed_pixels_adv']:.0f}")
    print(f"  消融像素数:   {metrics['perturbed_pixels_opt']:.0f}")
    print(f"  像素减少率:   {metrics['pixel_reduction']:.1f}%")
    print(f"  PSNR (原vs敌): {metrics['psnr_original_adv']:.2f} dB")
    print(f"  PSNR (原vs优): {metrics['psnr_original_opt']:.2f} dB")

    # 保存结果
    print(f"\n  保存结果到: {output_dir}/")
    Image.fromarray(img_np).save(output_dir / 'original.jpg')
    Image.fromarray(adv_np).save(output_dir / 'adversarial.jpg')
    Image.fromarray(optimized).save(output_dir / 'gma_optimized.jpg')

    save_comparison_grid(img_np, adv_np, optimized,
                        output_dir / 'comparison.png')

    # 保存指标
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("  ✓ 所有结果已保存")

    # 显示可视化
    if args.show:
        show_comparison(img_np, adv_np, optimized,
                       title=f"GMA Demo - {Path(args.image).stem}")

    print("\n  ✅ Demo完成！")


if __name__ == '__main__':
    main()
