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
