"""
MI-FGSM (Momentum Iterative FGSM) 攻击实现
参考 source code/MI-FGSM/untarget attack/MIFGSM.py
"""

import torch
import torch.nn as nn
import numpy as np


def mifgsm_attack(model: nn.Module,
                  image: torch.Tensor,
                  label: int,
                  eps: float = 8/255,
                  alpha: float = 2/255,
                  steps: int = 40,
                  decay: float = 0.9,
                  targeted: bool = False) -> torch.Tensor:
    """
    MI-FGSM攻击实现

    Args:
        model: 目标模型
        image: 输入图像 [C, H, W]
        label: 真实/目标标签
        eps: 最大扰动范围
        alpha: 每步步长
        steps: 迭代步数
        decay: 动量衰减因子
        targeted: 是否为定向攻击

    Returns:
        对抗样本
    """
    model.eval()

    adv = image.clone().detach()
    momentum = torch.zeros_like(image)

    for step in range(steps):
        adv.requires_grad_(True)
        output = model(adv.unsqueeze(0))
        loss = nn.functional.cross_entropy(output, torch.tensor([label]).to(adv.device))

        if targeted:
            loss = -loss

        model.zero_grad()
        loss.backward()

        # 计算梯度并归一化
        grad = adv.grad
        grad_norm = torch.norm(grad.view(grad.shape[0], -1), p=1, dim=1, keepdim=True)
        grad_norm = grad_norm.view_as(grad)
        grad_normalized = grad / (grad_norm + 1e-8)

        # 动量累积
        momentum = decay * momentum + grad_normalized

        # 更新对抗样本
        with torch.no_grad():
            adv = adv + alpha * torch.sign(momentum)
            delta = torch.clamp(adv - image, -eps, eps)
            adv = torch.clamp(image + delta, 0, 1)

        if (step + 1) % 10 == 0:
            print(f"  MI-FGSM step {step+1}/{steps}, loss: {loss.item():.4f}")

    return adv.detach()
