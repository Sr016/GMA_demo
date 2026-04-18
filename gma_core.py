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
        按照原代码逻辑：按幅度降序排列（高频在前）

        Args:
            channel: 单通道图像矩阵 [H, W]

        Returns:
            频域幅度排序矩阵 [H, W]，值越大表示越高频
        """
        import math

        f_transform = np.fft.fft2(channel.astype(float))
        f_shift = np.fft.fftshift(f_transform)

        # 计算幅度谱
        magnitude = np.abs(f_shift)

        # 高通滤波：只保留高频成分
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2

        # 使用较小的半径保留更多高频信息（原版用0.01）
        radius = int(np.sqrt(rows * cols * 0.01 / math.pi))

        mask = np.ones((rows, cols), dtype=float)
        y, x = np.ogrid[:rows, :cols]
        center_mask = (x - ccol)**2 + (y - crow)**2 <= radius**2
        mask[center_mask] = 0

        filtered_magnitude = magnitude * mask

        # 按幅度值降序排序（高频/高幅度在前）
        # 重要：原代码中 enumerate(flattened_indices_desc, start=1) 意味着值越大排名越靠前
        flattened = filtered_magnitude.flatten()
        sorted_indices_desc = np.argsort(-flattened)  # 降序排列
        
        # 创建排名矩阵：值越大表示频率越高
        frequency_matrix = np.zeros((rows, cols), dtype=float)
        for rank, idx in enumerate(sorted_indices_desc, start=1):
            row = idx // cols
            col = idx % cols
            frequency_matrix[row, col] = rank

        # 归一化到 [0, 1]
        frequency_matrix = frequency_matrix / (rows * cols)

        return frequency_matrix

    def combined_ranking(self, gradient_importance: np.ndarray,
                        frequency_importance: np.ndarray) -> np.ndarray:
        """
        联合排序（替代order.exe的核心功能）

        与原代码逻辑一致：
        combined = k * gradient + (1-k) * frequency

        对两个矩阵进行加权组合，然后返回按重要性降序排列的索引

        Args:
            gradient_importance: 梯度重要性矩阵
            frequency_importance: 频域幅度矩阵

        Returns:
            联合重要性矩阵（值越大表示越重要，应保留）
        """
        # 梯度归一化：取绝对值后按最大值归一化
        gradient_normalized = np.abs(gradient_importance) / (np.max(np.abs(gradient_importance)) + 1e-8)
        
        # 频率归一化
        frequency_normalized = frequency_importance / (224 * 224)

        # 原代码：combined = k * gradient + (1-k) * frequency
        # k 越大越依赖梯度，k 越小越依赖频率
        combined = self.slope_k * gradient_normalized + \
                   (1 - self.slope_k) * frequency_normalized

        return combined

    def ablation(self, adversarial_sample: np.ndarray,
                 original_image: np.ndarray,
                 adversarial_class: int,
                 model: nn.Module,
                 predict_func,
                 original_class: int,
                 object_mask: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        完整的GMA消融流程 - 与原代码逻辑完全一致

        核心逻辑：
        1. 计算梯度重要性（对对抗类别的梯度）
        2. 计算频域幅度（高通滤波排序）
        3. 联合排序
        4. 二分搜索找到最大可消除像素数

        Args:
            adversarial_sample: 对抗样本 [H, W, 3] 像素值 [0, 255]
            original_image: 原始图像 [H, W, 3] 像素值 [0, 255]
            adversarial_class: 对抗样本的预测类别
            model: 神经网络模型
            predict_func: 预测函数
            original_class: 原始图像的类别
            object_mask: 前景掩码

        Returns:
            (优化后的图像, 统计信息)
        """
        print("  [1/4] 初始化...")
        height, width, channels = adversarial_sample.shape
        total_pixels = height * width * channels

        # 转换格式：[H, W, 3] -> [3, H, W]
        adv_channels = np.transpose(adversarial_sample.astype(np.float64), (2, 0, 1))
        orig_channels = np.transpose(original_image.astype(np.float64), (2, 0, 1))

        # 计算梯度重要性（对对抗类别的梯度）
        print("  [2/4] 计算梯度重要性...")
        gradient_importance = self.compute_gradient_importance(
            torch.from_numpy(adversarial_sample / 255.0).permute(2, 0, 1),
            model, adversarial_class
        )
        # 转换为 [3, H, W]
        gradient_importance = np.transpose(gradient_importance, (1, 2, 0))
        print(f"    梯度重要性形状: {gradient_importance.shape}")

        # 计算频域幅度 - 基于对抗样本图像
        print("  [3/4] 计算频域幅度...")
        frequency_importance = np.zeros((height, width, channels))
        for c in range(3):
            frequency_importance[:, :, c] = self.high_pass_filter(adversarial_sample[:, :, c])

        # 联合排序
        print("  [4/4] 联合排序与消融...")
        combined = self.combined_ranking(gradient_importance, frequency_importance)
        print(f"    combined形状: {combined.shape}, total_pixels={total_pixels}")

        # 应用前景掩码 - 背景像素增加惩罚值，使其更容易被消除
        if object_mask is not None:
            # 背景区域（mask=0）增加惩罚，优先级降低
            combined = combined + (1 - object_mask) * 1000

        # GMA核心：消除低重要性像素
        # 展平并排序（值越小优先级越低，越先被消除）
        flattened = combined.flatten()
        sorted_indices = np.argsort(flattened)

        # 预计算消除顺序（低优先级在前）
        remove_order = []
        for idx in sorted_indices:
            c = idx // (width * height)
            r = idx % (width * height)
            h = r // width
            w = r % width
            remove_order.append((c, h, w))

        # 二分搜索最大可消除像素数
        # 关键：检查是否恢复到原始类别（而不是是否等于对抗类别）
        left = 0
        right = len(remove_order)
        max_removed = 0
        best_result = None

        print(f"    二分搜索最优消除量 (范围 0-{right})...")

        # 使用迭代版本而不是条件循环，与原代码一致
        iterative_num = 1
        flag = 1  # 标记上一步是否成功

        while right - left != 1:
            mid = (left + right) // 2
            pixels_to_remove = int(mid)

            # 创建测试图像：消除mid个低优先级像素
            test_channels = adv_channels.copy()
            for i in range(pixels_to_remove):
                c, h, w = remove_order[i]
                test_channels[c, h, w] = orig_channels[c, h, w]

            # 转换为 [H, W, 3] 进行预测
            test_img = np.transpose(test_channels, (1, 2, 0)).astype(np.uint8)
            pred_class = predict_func(test_img)

            print(f"    迭代 {iterative_num}: 测试消除 {pixels_to_remove} 像素, "
                  f"预测类别={pred_class}, 原类别={original_class}, "
                  f"flag={'成功' if pred_class != original_class else '失败'}")

            if pred_class == original_class:
                # 恢复到原始类别，记录并向左搜索
                flag = 0
                right = mid
            else:
                # 仍为对抗类别，可以继续消除更多像素
                flag = 1
                max_removed = pixels_to_remove
                best_result = test_channels.copy()
                left = mid

            iterative_num += 1

        # 使用 last_matrix（flag=1时的矩阵，即最后一个仍保持攻击成功的矩阵）
        if best_result is None:
            # 如果没有找到有效的消除量，保持原始对抗样本
            result_channels = adv_channels.copy()
        else:
            result_channels = best_result

        # 转换为最终格式 [H, W, 3]
        final_result = np.transpose(result_channels, (1, 2, 0)).astype(np.uint8)

        stats = {
            'iterations': iterative_num,
            'min_pixels': max_removed,
            'ssim': 0,
            'attack_success': max_removed > 0
        }

        # 验证结果
        verify_class = predict_func(final_result)
        print(f"  ✓ 消融完成:")
        print(f"    消除像素数: {max_removed}/{total_pixels} ({100*max_removed/total_pixels:.1f}%)")
        print(f"    验证类别: {verify_class}, 原始类别: {original_class}")
        print(f"    攻击{'仍有效' if verify_class != original_class else '已失效'}")

        return final_result, stats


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
