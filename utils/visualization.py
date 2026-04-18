"""
可视化工具模块
"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from typing import Dict


def show_comparison(original: np.ndarray, adversarial: np.ndarray,
                   optimized: np.ndarray, title: str = "GMA Demo") -> None:
    """
    并排显示三图对比

    Args:
        original: 原图
        adversarial: 对抗样本
        optimized: GMA优化后
        title: 图像标题
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    images = [original, adversarial, optimized]
    titles = ['Original', 'Adversarial (PGD)', 'GMA Optimized']

    for ax, img, t in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=14, fontweight='bold')
        ax.axis('off')

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def plot_ablation_process(original: np.ndarray,
                         adversarial: np.ndarray,
                         gma_result: np.ndarray,
                         ablation_mask: np.ndarray) -> None:
    """
    显示消融过程

    Args:
        original: 原图
        adversarial: 对抗样本
        gma_result: 消融结果
        ablation_mask: 消融掩码（哪些像素被修改）
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    images = [
        original,
        adversarial,
        gma_result,
        ablation_mask * 255
    ]
    titles = [
        'Original',
        'Adversarial',
        'GMA Result',
        'Ablation Mask'
    ]

    for ax, img, t in zip(axes, images, titles):
        ax.imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        ax.set_title(t, fontsize=12)
        ax.axis('off')

    plt.tight_layout()
    plt.show()


def plot_metrics_comparison(metrics: Dict[str, float]) -> None:
    """
    绘制指标对比条形图

    Args:
        metrics: 包含各项指标的字典
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    keys = ['SSIM', 'Pixels Changed', 'Pixel Reduction (%)']
    values = [
        metrics.get('ssim_improvement', 0),
        metrics.get('perturbed_pixels_opt', 0) / 10000,  # 缩放以便显示
        metrics.get('pixel_reduction', 0)
    ]

    bars = ax.bar(keys, values, color=['#2ecc71', '#e74c3c', '#3498db'])

    # 添加数值标签
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}', ha='center', va='bottom')

    ax.set_ylabel('Value')
    ax.set_title('GMA Performance Metrics')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def save_comparison_grid(original: np.ndarray, adversarial: np.ndarray,
                        optimized: np.ndarray, save_path: str) -> None:
    """
    保存对比图到文件

    Args:
        original, adversarial, optimized: 三张图像
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    images = [original, adversarial, optimized]
    titles = ['Original', 'Adversarial', 'GMA Optimized']

    for ax, img, t in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(t, fontsize=12)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_multi_attack_comparison(all_results: list, original_class: int, save_path: str) -> None:
    """
    保存多种攻击方式的对比图

    Args:
        all_results: 包含所有攻击结果的列表
        original_class: 原始图像类别
        save_path: 保存路径
    """
    n_attacks = len(all_results)
    fig, axes = plt.subplots(n_attacks, 4, figsize=(16, 4 * n_attacks))

    if n_attacks == 1:
        axes = axes.reshape(1, -1)

    for row, result in enumerate(all_results):
        attack_name = result['attack_name'].upper()
        metrics = result['metrics']
        attack_works = "✓" if result['attack_works'] else "✗"

        # 第一列：原始图像
        axes[row, 0].imshow(result['original'])
        axes[row, 0].set_title(f'Original\nClass: {original_class}', fontsize=11)
        axes[row, 0].axis('off')

        # 第二列：对抗样本
        axes[row, 1].imshow(result['adversarial'])
        axes[row, 1].set_title(
            f'{attack_name} Attack\nClass: {result["adversarial_class"]}\n'
            f'SSIM: {metrics["ssim_original_adv"]:.4f}\n'
            f'PSNR: {metrics["psnr_original_adv"]:.2f} dB',
            fontsize=11
        )
        axes[row, 1].axis('off')

        # 第三列：GMA优化后
        axes[row, 2].imshow(result['gma_optimized'])
        axes[row, 2].set_title(
            f'GMA Optimized ({attack_name})\nClass: {result["gma_class"]} {attack_works}\n'
            f'SSIM: {metrics["ssim_original_opt"]:.4f}\n'
            f'PSNR: {metrics["psnr_original_opt"]:.2f} dB',
            fontsize=11
        )
        axes[row, 2].axis('off')

        # 第四列：差异图（对抗 - GMA）
        diff = np.abs(result['adversarial'].astype(float) - result['gma_optimized'].astype(float))
        diff_display = (diff / diff.max() * 255).astype(np.uint8) if diff.max() > 0 else diff.astype(np.uint8)
        axes[row, 3].imshow(diff_display)
        axes[row, 3].set_title(
            f'Difference Map\nPixels removed: {result["stats"]["min_pixels"]:,}\n'
            f'Removal rate: {metrics["pixel_reduction"]:.1f}%',
            fontsize=11
        )
        axes[row, 3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_multi_attack_metrics(all_results: list, save_path: str) -> None:
    """
    绘制多种攻击方式的指标对比条形图

    Args:
        all_results: 包含所有攻击结果的列表
        save_path: 保存路径
    """
    n_attacks = len(all_results)
    attack_names = [r['attack_name'].upper() for r in all_results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # SSIM 对比
    ssim_before = [r['metrics']['ssim_original_adv'] for r in all_results]
    ssim_after = [r['metrics']['ssim_original_opt'] for r in all_results]
    x = np.arange(n_attacks)
    width = 0.35
    axes[0].bar(x - width/2, ssim_before, width, label='Before GMA', color='#e74c3c', alpha=0.8)
    axes[0].bar(x + width/2, ssim_after, width, label='After GMA', color='#2ecc71', alpha=0.8)
    axes[0].set_ylabel('SSIM')
    axes[0].set_title('SSIM Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(attack_names)
    axes[0].legend()
    axes[0].set_ylim(0, 1)

    # PSNR 对比
    psnr_before = [r['metrics']['psnr_original_adv'] for r in all_results]
    psnr_after = [r['metrics']['psnr_original_opt'] for r in all_results]
    axes[1].bar(x - width/2, psnr_before, width, label='Before GMA', color='#e74c3c', alpha=0.8)
    axes[1].bar(x + width/2, psnr_after, width, label='After GMA', color='#2ecc71', alpha=0.8)
    axes[1].set_ylabel('PSNR (dB)')
    axes[1].set_title('PSNR Comparison')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(attack_names)
    axes[1].legend()

    # 像素消除率
    pixel_reduction = [r['metrics']['pixel_reduction'] for r in all_results]
    colors = ['#2ecc71' if r['attack_works'] else '#e74c3c' for r in all_results]
    bars = axes[2].bar(attack_names, pixel_reduction, color=colors, alpha=0.8)
    axes[2].set_ylabel('Pixel Removal Rate (%)')
    axes[2].set_title('GMA Effectiveness')
    axes[2].set_ylim(0, 100)
    for bar, val in zip(bars, pixel_reduction):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
