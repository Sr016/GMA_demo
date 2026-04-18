"""
GMA (Gradient-Magnitude Ablation) 核心算法
Python实现，跨平台兼容
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict


class GMACore:
    """GMA核心算法类"""

    def __init__(self, slope_k: float = 0.03):
        """
        初始化GMA

        Args:
            slope_k: 梯度-频域联合排序的斜率参数
                     k=1: 仅用梯度重要性
                     k=0: 仅用频域幅度
                     k=0.03: 论文默认值
        """
        self.slope_k = slope_k

    def compute_gradient_importance(self, image: torch.Tensor, model: nn.Module,
                                    target_class: int) -> np.ndarray:
        """
        计算像素梯度重要性（对应order.exe的第一个输入）

        Args:
            image: 图像张量 [C, H, W]，像素值[0,255]或[0,1]
            model: 神经网络模型
            target_class: 目标类别索引

        Returns:
            梯度重要性矩阵 [C, H, W]
        """
        import torchvision.transforms as transforms
        
        model.eval()
        img = image.clone().detach().float()
        
        # 如果输入是[0,255]，归一化到[0,1]
        if img.max() > 1.0:
            img = img / 255.0
        
        # ImageNet标准化
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        img = normalize(img)
        img = img.requires_grad_(True)

        output = model(img.unsqueeze(0))
        score = output[0, target_class]

        model.zero_grad()
        score.backward(retain_graph=True)

        gradients = img.grad.cpu().detach().numpy()
        return gradients

    def high_pass_filter(self, channel: np.ndarray) -> np.ndarray:
        """
        高通滤波计算频域幅度（对应order.exe的第二个输入）

        Args:
            channel: 单通道图像矩阵 [H, W]

        Returns:
            频域幅度排序矩阵 [H, W]
        """
        import math

        f_transform = np.fft.fft2(channel)
        f_shift = np.fft.fftshift(f_transform)

        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2

        radius = int(np.sqrt(rows * cols * 0.01 / math.pi))

        mask = np.ones((rows, cols), dtype=np.uint8)
        y, x = np.ogrid[:rows, :cols]
        center_mask = (x - ccol)**2 + (y - crow)**2 <= radius**2
        mask[center_mask] = 0

        filtered_f_shift = f_shift * mask
        filtered_f = np.fft.ifftshift(filtered_f_shift)
        filtered_image = np.fft.ifft2(filtered_f)
        filtered_image = np.abs(filtered_image)

        flattened_indices_desc = np.argsort(filtered_image.flatten())[::-1]
        frequency_matrix = np.empty_like(filtered_image, dtype=int)

        for rank, idx in enumerate(flattened_indices_desc, start=1):
            row, col = divmod(idx, filtered_image.shape[1])
            frequency_matrix[row, col] = rank

        return frequency_matrix

    def combined_ranking(self, gradient_importance: np.ndarray,
                        frequency_importance: np.ndarray) -> np.ndarray:
        """
        联合排序（替代order.exe的核心功能）

        对两个矩阵进行加权组合，然后返回按重要性升序排列的索引

        Args:
            gradient_importance: 梯度重要性矩阵
            frequency_importance: 频域幅度矩阵

        Returns:
            联合重要性矩阵（值越小表示越容易被消融）
        """
        gradient_normalized = gradient_importance / (np.max(np.abs(gradient_importance)) + 1e-8)
        frequency_normalized = frequency_importance / (224 * 224)

        combined = self.slope_k * np.abs(gradient_normalized) + \
                   (1 - self.slope_k) * frequency_normalized

        return combined

    def binary_search_ablation(self, adversarial_sample: np.ndarray,
                               original_image: np.ndarray,
                               predict_func,
                               original_class: int,
                               combined_ranking_matrix: np.ndarray,
                               max_iterations: int = 50) -> Tuple[np.ndarray, Dict]:
        """
        二分搜索找到最小有效像素数（替代原GMA.py的二分逻辑）

        Args:
            adversarial_sample: 对抗样本 [H, W, 3]
            original_image: 原图 [H, W, 3]
            predict_func: 预测函数，返回预测类别
            original_class: 原图类别
            combined_ranking_matrix: 联合排序矩阵
            max_iterations: 最大迭代次数

        Returns:
            消融后的对抗样本和统计数据
        """
        height, width, channels = adversarial_sample.shape
        total_pixels = height * width * channels

        # 展平排序矩阵获取排序索引
        flattened_combined = combined_ranking_matrix.flatten()
        sorted_indices = np.argsort(flattened_combined)

        # 转换为3D索引
        index_matrix = np.array([np.unravel_index(idx, combined_ranking_matrix.shape)
                                 for idx in sorted_indices])

        # 转换通道顺序 [H, W, 3] -> [3, H, W]
        adv_channels = np.transpose(adversarial_sample.astype(np.float64), (2, 0, 1))
        orig_channels = np.transpose(original_image.astype(np.float64), (2, 0, 1))

        # 首先验证对抗样本确实能欺骗模型
        test_adv = np.transpose(adv_channels, (1, 2, 0)).astype(np.uint8)
        adv_pred = predict_func(test_adv)
        print(f"  调试: 对抗样本预测={adv_pred}, 原类别={original_class}, 攻击有效={adv_pred != original_class}")

        # 首先验证原图类别
        test_orig = np.transpose(orig_channels.astype(np.uint8), (1, 2, 0))
        orig_pred = predict_func(test_orig)
        print(f"  调试: 原图预测={orig_pred}")

        # 二分搜索：找到需要消除的最小像素数（从高重要性像素开始消除）
        left, right = 0, total_pixels
        result_matrix = adv_channels.copy()
        last_valid_matrix = adv_channels.copy()
        stats = {'iterations': 0, 'min_pixels': 0, 'ssim': 0}

        while right - left > 1 and stats['iterations'] < max_iterations:
            mid = (left + right) // 2
            # 计算需要消除的像素数：消除低重要性的像素
            pixels_to_remove = mid

            print(f"  迭代 {stats['iterations']+1}: 消除 {pixels_to_remove} 个低重要性像素")

            # 从低重要性像素开始消除（正向遍历 index_matrix）
            test_matrix = adv_channels.copy()
            for i in range(pixels_to_remove):
                c, h, w = index_matrix[i]
                test_matrix[c, h, w] = orig_channels[c, h, w]

            # 调试：检查消除了多少像素
            diff_count = np.sum(np.abs(test_matrix - adv_channels) > 0.1)
            print(f"    -> 实际消除: {diff_count} 个像素位置")

            test_image = np.transpose(test_matrix, (1, 2, 0)).astype(np.uint8)
            predicted_class = predict_func(test_image)

            stats['iterations'] += 1

            # 调试：打印预测结果
            attack_still_success = (predicted_class != original_class)
            print(f"    -> 预测类别: {predicted_class}, 原类别: {original_class}, 攻击成功: {attack_still_success}")

            if predicted_class != original_class:
                # 攻击仍然成功，尝试消除更多像素
                right = mid
                last_valid_matrix = test_matrix.copy()
            else:
                # 攻击失败，需要保留更多像素（消除更少）
                left = mid

        stats['min_pixels'] = right
        result_matrix = last_valid_matrix

        # 调试：检查结果矩阵是否与原始对抗样本不同
        diff_count = np.sum(np.abs(result_matrix - adv_channels) > 0.1)
        print(f"  调试: result_matrix与adv_channels差异像素数: {diff_count}")

        return np.transpose(result_matrix, (1, 2, 0)).astype(np.uint8), stats

    def ablation(self, adversarial_sample: np.ndarray,
                 original_image: np.ndarray,
                 adversarial_class: int,
                 model: nn.Module,
                 predict_func,
                 original_class: int,
                 object_mask: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        完整的GMA消融流程

        Args:
            adversarial_sample: 对抗样本 [H, W, 3]
            original_image: 原图 [H, W, 3]
            adversarial_class: 对抗样本的错误类别
            model: 神经网络模型
            predict_func: 预测函数
            original_class: 原图真实类别
            object_mask: 前景/背景分割掩码 [H, W] (可选)

        Returns:
            消融后的对抗样本和统计数据
        """
        print("  [1/4] 计算梯度重要性...")
        gradient_importance = self.compute_gradient_importance(
            torch.from_numpy(adversarial_sample / 255.0).permute(2, 0, 1),
            model, adversarial_class
        )

        print("  [2/4] 计算频域幅度...")
        frequency_importance = np.zeros((3, 224, 224))
        for c in range(3):
            frequency_importance[c] = self.high_pass_filter(adversarial_sample[:, :, c])

        print("  [3/4] 联合排序...")
        combined = self.combined_ranking(gradient_importance, frequency_importance)

        # 应用前景掩码（如果提供）
        if object_mask is not None:
            print("  [3.5/4] 应用前景掩码...")
            for c in range(3):
                for i in range(224):
                    for j in range(224):
                        if object_mask[i, j] == 1:
                            combined[c, i, j] += 500000

        print("  [4/4] 二分搜索最小有效像素...")
        result, stats = self.binary_search_ablation(
            adversarial_sample, original_image,
            predict_func, original_class,
            combined
        )

        return result, stats


def compute_metrics(original: np.ndarray, adversarial: np.ndarray,
                    optimized: np.ndarray) -> Dict:
    """
    计算评估指标

    Args:
        original: 原图
        adversarial: 对抗样本
        optimized: GMA优化后的样本

    Returns:
        指标字典
    """
    from skimage.metrics import structural_similarity as ssim

    metrics = {}

    # SSIM
    metrics['ssim_original_adv'] = ssim(original, adversarial, channel_axis=2)
    metrics['ssim_original_opt'] = ssim(original, optimized, channel_axis=2)
    metrics['ssim_improvement'] = metrics['ssim_original_opt'] - metrics['ssim_original_adv']

    # 篡改像素数
    diff_adv = np.abs(original.astype(float) - adversarial.astype(float))
    diff_opt = np.abs(original.astype(float) - optimized.astype(float))

    metrics['perturbed_pixels_adv'] = np.sum(diff_adv > 1) / 3
    metrics['perturbed_pixels_opt'] = np.sum(diff_opt > 1) / 3
    metrics['pixel_reduction'] = (1 - metrics['perturbed_pixels_opt'] /
                                  max(metrics['perturbed_pixels_adv'], 1)) * 100

    return metrics
