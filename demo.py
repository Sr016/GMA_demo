#!/usr/bin/env python3
"""
GMA (Gradient-Magnitude Ablation) Demo - 多攻击方式对比
演示GMA对不同攻击方法（PGD, MI-FGSM, C&W）的优化效果

使用示例:
    python demo.py --image samples/1.png --model alexnet --attacks pgd mifgsm cw
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path
from collections import OrderedDict

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).parent))

from models.model_loader import load_model, preprocess_image, load_image, predict
from gma_core import GMACore
from utils.visualization import save_multi_attack_comparison, plot_metrics_comparison
from utils.helpers import compute_all_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='GMA Demo - Multi-Attack Comparison')
    parser.add_argument('--image', type=str, required=True,
                       help='输入图像路径')
    parser.add_argument('--model', type=str, default='alexnet',
                       help='模型名称 (alexnet/vgg16/resnet50)')
    parser.add_argument('--weights', type=str, default=None,
                       help='模型权重路径 (可选)')
    parser.add_argument('--attacks', nargs='+', default=['pgd', 'mifgsm', 'cw'],
                       choices=['pgd', 'mifgsm', 'cw'],
                       help='攻击方法列表')
    parser.add_argument('--eps', type=float, default=8,
                       help='最大扰动范围（像素空间，默认 8 pixels）')
    parser.add_argument('--steps', type=int, default=1000,
                       help='攻击迭代步数 (默认 1000)')
    parser.add_argument('--alpha', type=float, default=2,
                       help='PGD/MI-FGSM每步步长（像素空间，默认 2 pixels）')
    parser.add_argument('--slope', type=float, default=0.03,
                       help='GMA斜率参数 (0~1)')
    parser.add_argument('--output', type=str, default='results',
                       help='输出目录')
    parser.add_argument('--show', action='store_true',
                       help='显示可视化结果')
    return parser.parse_args()


def tensor_to_np(tensor):
    """将张量 [0,1] 像素空间 或 归一化空间 转换为 numpy 数组 [H, W, 3] uint8"""
    arr = tensor.cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)
    arr = np.clip(arr, 0, 1)
    return (arr * 255).astype(np.uint8)


def main():
    args = parse_args()

    print("=" * 70)
    print("  GMA Demo - 多攻击方式对比")
    print("=" * 70)

    if not os.path.exists(args.image):
        print(f"✗ 图像文件不存在: {args.image}")
        return

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  ✓ 设备: {device}")

    # 1. 加载模型
    print("\n[1/5] 加载模型...")
    model = load_model(model_name=args.model, weights_path=args.weights)
    model = model.to(device)
    model.eval()
    print(f"  ✓ 模型: {args.model}")

    # 2. 加载图像
    print("[2/5] 加载图像...")
    img_pil = load_image(args.image).resize((224, 224))
    img_tensor = preprocess_image(img_pil).to(device)
    img_np = np.array(img_pil)

    original_image_matrix = np.zeros((3, 224, 224), dtype=np.float64)
    original_image_matrix[0] = img_np[:, :, 0]
    original_image_matrix[1] = img_np[:, :, 1]
    original_image_matrix[2] = img_np[:, :, 2]

    # 3. 原始图像预测
    print("[3/5] 原始图像预测...")
    orig_class, orig_conf = predict(model, img_tensor)
    print(f"  ✓ 原始类别: {orig_class}, 置信度: {orig_conf:.4f}")

    # 4. 生成所有攻击方式的对抗样本
    print(f"\n[4/5] 生成对抗样本 ({', '.join(args.attacks)})...")
    print(f"  [DEBUG] args.eps = {args.eps}, 8/255 = {8/255}")

    attack_results = OrderedDict()
    from attacks.pgd import pgd_attack
    from attacks.mifgsm import mifgsm_attack
    from attacks.cw import cw_attack

    for attack_name in args.attacks:
        print(f"\n  --- {attack_name.upper()} ---")
        start_time = time.time()

        if attack_name == 'pgd':
            adv_tensor = pgd_attack(
                model=model, image=img_tensor, label=orig_class,
                original_image=original_image_matrix,
                eps=args.eps, alpha=args.alpha, steps=args.steps,
                targeted=False, random_init=True, seed=42,
                check_attack_every_n_steps=50
            )
        elif attack_name == 'mifgsm':
            adv_tensor = mifgsm_attack(
                model=model, image=img_tensor, label=orig_class,
                original_image=original_image_matrix,
                eps=args.eps, alpha=args.alpha, steps=args.steps,
                decay=1.0, targeted=False, check_attack_every_n_steps=50
            )
        elif attack_name == 'cw':
            adv_tensor = cw_attack(
                model=model, image=img_tensor, label=orig_class,
                iterations=min(args.steps, 50)
            )

        adv_time = time.time() - start_time

        # 统一转换为像素空间 [0,1] 用于显示
        adv_np = tensor_to_np(adv_tensor)

        # 预测：像素空间 -> 归一化空间
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        adv_for_predict = (adv_tensor - mean) / std
        adv_class, adv_conf = predict(model, adv_for_predict)

        print(f"    攻击成功: {orig_class} -> {adv_class} (置信度: {adv_conf:.4f})")
        print(f"    耗时: {adv_time:.2f}s")

        attack_results[attack_name] = {
            'adversarial_np': adv_np,
            'adversarial_tensor': adv_tensor,
            'class': adv_class,
            'confidence': adv_conf,
            'attack_time': adv_time
        }

    # 5. GMA消融
    print(f"\n[5/5] GMA消融 (斜率={args.slope})...")

    gma = GMACore(slope_k=args.slope)

    def predict_func(img_np_input):
        img_pil = Image.fromarray(img_np_input.astype(np.uint8))
        img_tensor = preprocess_image(img_pil).to(device)
        return predict(model, img_tensor)[0]

    all_results = []

    for attack_name, result in attack_results.items():
        print(f"\n  --- {attack_name.upper()} + GMA ---")
        start_time = time.time()

        optimized, stats = gma.ablation(
            adversarial_sample=result['adversarial_np'],
            original_image=img_np,
            adversarial_class=result['class'],
            model=model,
            predict_func=predict_func,
            original_class=orig_class
        )

        gma_time = time.time() - start_time
        opt_class = predict_func(optimized)

        metrics = compute_all_metrics(img_np, result['adversarial_np'], optimized)

        print(f"    消除像素: {stats['min_pixels']} ({100*stats['min_pixels']/150528:.1f}%)")
        print(f"    SSIM: {metrics['ssim_original_adv']:.4f} -> {metrics['ssim_original_opt']:.4f}")
        print(f"    PSNR: {metrics['psnr_original_adv']:.2f} -> {metrics['psnr_original_opt']:.2f} dB")
        print(f"    攻击仍有效: {opt_class != orig_class}")
        print(f"    耗时: {gma_time:.2f}s")

        all_results.append({
            'attack_name': attack_name,
            'original': img_np,
            'adversarial': result['adversarial_np'],
            'gma_optimized': optimized,
            'original_class': orig_class,
            'adversarial_class': result['class'],
            'gma_class': opt_class,
            'attack_works': opt_class != orig_class,
            'metrics': metrics,
            'stats': stats
        })

    # 打印汇总表格
    print("\n" + "=" * 70)
    print("  结果汇总")
    print("=" * 70)
    print(f"  原始图像类别: {orig_class}")
    print("-" * 70)
    print(f"  {'攻击方法':<10} {'攻击后类别':<12} {'GMA后类别':<12} {'SSIM提升':<10} {'PSNR提升':<10} {'像素消除率':<10}")
    print("-" * 70)

    for r in all_results:
        ssim_imp = r['metrics']['ssim_improvement']
        psnr_imp = r['metrics']['psnr_original_opt'] - r['metrics']['psnr_original_adv']
        pix_red = r['metrics']['pixel_reduction']
        attack_works = "✓" if r['attack_works'] else "✗"
        print(f"  {r['attack_name']:<10} {r['adversarial_class']:<12} {r['gma_class']:<12} "
              f"{ssim_imp:+.4f}     {psnr_imp:+.2f} dB   {pix_red:.1f}% {attack_works}")

    print("-" * 70)

    # 保存对比图
    print(f"\n  保存结果到: {output_dir}/")
    Image.fromarray(img_np).save(output_dir / 'original.jpg')

    save_multi_attack_comparison(
        all_results, orig_class,
        output_dir / 'comparison.png'
    )

    # 保存详细指标
    detailed_metrics = []
    for r in all_results:
        detailed_metrics.append({
            'attack': r['attack_name'],
            'original_class': int(r['original_class']),
            'adversarial_class': int(r['adversarial_class']),
            'gma_class': int(r['gma_class']),
            'attack_works': r['attack_works'],
            'ssim_before': float(r['metrics']['ssim_original_adv']),
            'ssim_after': float(r['metrics']['ssim_original_opt']),
            'ssim_improvement': float(r['metrics']['ssim_improvement']),
            'psnr_before': float(r['metrics']['psnr_original_adv']),
            'psnr_after': float(r['metrics']['psnr_original_opt']),
            'psnr_improvement': float(r['metrics']['psnr_original_opt'] - r['metrics']['psnr_original_adv']),
            'pixels_removed': int(r['stats']['min_pixels']),
            'pixel_reduction_rate': float(r['metrics']['pixel_reduction']),
        })

    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(detailed_metrics, f, indent=2)

    print("  ✓ 所有结果已保存")
    print("\n  ✅ Demo完成！")


if __name__ == '__main__':
    main()
