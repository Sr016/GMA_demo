"""
PGD (Projected Gradient Descent) 攻击实现
非目标攻击版本 - 对应 source code/PGD/Li/untarget attack/attack.py
"""

import torch
import torch.nn as nn
import numpy as np


def pgd_attack(model: nn.Module,
               image: torch.Tensor,
               label: int,
               eps: float = 8/255,
               alpha: float = 2/255,
               steps: int = 40,
               targeted: bool = False,
               random_init: bool = True,
               seed: int = 42) -> torch.Tensor:
    """
    PGD攻击实现

    Args:
        model: 目标模型
        image: 输入图像 [C, H, W]，归一化到 [0, 1]
        label: 真实标签（非目标）或目标标签（目标攻击）
        eps: 最大扰动范围
        alpha: 每步步长
        steps: 迭代步数
        targeted: 是否为定向攻击
        random_init: 是否使用随机初始化
        seed: 随机种子

    Returns:
        对抗样本
    """
    model.eval()

    # 设置随机种子
    if random_init:
        torch.manual_seed(seed)
        np.random.seed(seed)

    # 克隆原始图像
    adv = image.clone().detach()

    # 随机初始化扰动（提高攻击成功率）
    if random_init:
        adv = adv + torch.empty_like(adv).uniform_(-eps, eps)
        delta = torch.clamp(adv - image, -eps, eps)
        adv = torch.clamp(image + delta, 0, 1)

    for step in range(steps):
        adv.requires_grad_(True)

        output = model(adv.unsqueeze(0))
        loss = nn.functional.cross_entropy(output, torch.tensor([label]).to(adv.device))

        if targeted:
            loss = -loss  # 定向攻击

        model.zero_grad()
        loss.backward()

        # 梯度符号
        grad_sign = adv.grad.data.sign()

        # 更新对抗样本
        with torch.no_grad():
            adv = adv + alpha * grad_sign

            # 投影到扰动范围内
            delta = torch.clamp(adv - image, -eps, eps)
            adv = torch.clamp(image + delta, 0, 1)

        if (step + 1) % 10 == 0:
            print(f"  PGD step {step+1}/{steps}, loss: {loss.item():.4f}")

    return adv.detach()


def pgd_attack_batch(model: nn.Module,
                     images: torch.Tensor,
                     labels: torch.Tensor,
                     eps: float = 8/255,
                     alpha: float = 2/255,
                     steps: int = 40) -> torch.Tensor:
    """
    批量PGD攻击
    """
    model.eval()
    adv_images = images.clone().detach()

    for step in range(steps):
        adv_images.requires_grad_(True)
        outputs = model(adv_images)
        loss = nn.functional.cross_entropy(outputs, labels)

        model.zero_grad()
        loss.backward()

        grad_sign = adv_images.grad.data.sign()
        with torch.no_grad():
            adv_images = adv_images + alpha * grad_sign
            delta = torch.clamp(adv_images - images, -eps, eps)
            adv_images = torch.clamp(images + delta, 0, 1)

    return adv_images.detach()
