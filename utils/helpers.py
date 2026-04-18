"""
工具函数：指标计算、图像处理等
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """计算SSIM"""
    return ssim(img1, img2, channel_axis=2, data_range=255)


def count_perturbed_pixels(original: np.ndarray, modified: np.ndarray,
                          threshold: int = 0) -> int:
    """
    统计被修改的像素数量（任一通道有差异即算修改）

    Args:
        original: 原图
        modified: 修改后的图像
        threshold: 判定为修改的阈值（0表示任何变化都计入）

    Returns:
        修改像素数
    """
    diff = np.abs(original.astype(float) - modified.astype(float))
    # 任一通道有差异就算作修改
    pixel_changed = np.any(diff > threshold, axis=2)
    return np.sum(pixel_changed)


def compute_all_metrics(original: np.ndarray,
                       adversarial: np.ndarray,
                       optimized: np.ndarray) -> dict:
    """
    计算所有评估指标

    Returns:
        指标字典
    """
    metrics = {}

    # SSIM
    metrics['ssim_original_adv'] = float(calculate_ssim(original, adversarial))
    metrics['ssim_original_opt'] = float(calculate_ssim(original, optimized))
    metrics['ssim_improvement'] = metrics['ssim_original_opt'] - metrics['ssim_original_adv']

    # PSNR
    metrics['psnr_original_adv'] = float(calculate_psnr(original, adversarial))
    metrics['psnr_original_opt'] = float(calculate_psnr(original, optimized))

    # 篡改像素
    metrics['perturbed_pixels_adv'] = int(count_perturbed_pixels(original, adversarial))
    metrics['perturbed_pixels_opt'] = int(count_perturbed_pixels(original, optimized))

    if metrics['perturbed_pixels_adv'] > 0:
        metrics['pixel_reduction'] = float((1 - metrics['perturbed_pixels_opt'] /
                                      metrics['perturbed_pixels_adv']) * 100)
    else:
        metrics['pixel_reduction'] = 0.0

    # 攻击成功率
    # (需要在主程序中计算)

    return metrics


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """计算PSNR"""
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def generate_object_mask(mask_path: str, size: tuple = (224, 224)) -> np.ndarray:
    """
    从分割掩码图像生成前景掩码

    Args:
        mask_path: 掩码图像路径（红色区域为前景）
        size: 目标尺寸

    Returns:
        二值掩码矩阵
    """
    mask_img = Image.open(mask_path).resize(size).convert('RGB')
    mask_array = np.array(mask_img)

    # 红色区域 (R>150, G<50, B<50) 判定为前景
    r, g, b = mask_array[:, :, 0], mask_array[:, :, 1], mask_array[:, :, 2]
    object_mask = (r > 150) & (g < 50) & (b < 50)

    return object_mask.astype(np.float64)
