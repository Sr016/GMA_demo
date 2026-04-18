"""
C&W (Carlini & Wagner) 攻击实现
参考 source code/C&W/untarget attack/CW.py
"""

import torch
import torch.nn as nn
import numpy as np


def cw_attack(model: nn.Module,
              image: torch.Tensor,
              label: int,
              c: float = 1.0,
              iterations: int = 100,
              learning_rate: float = 0.01,
              targeted: bool = False) -> torch.Tensor:
    """
    C&W攻击简化实现

    Args:
        model: 目标模型
        image: 输入图像 [C, H, W]
        label: 真实/目标标签
        c: 置信度参数
        iterations: 迭代次数
        learning_rate: 学习率
        targeted: 是否为定向攻击

    Returns:
        对抗样本
    """
    model.eval()

    # 初始化扰动变量
    w = torch.zeros_like(image, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=learning_rate)

    # 图像边界
    box_min = (0 - image) / 1.0
    box_max = (1 - image) / 1.0

    for i in range(iterations):
        optimizer.zero_grad()

        # 约束扰动
        w_np = w.detach().cpu().numpy()
        w_np = np.clip(w_np, box_min.cpu().numpy(), box_max.cpu().numpy())
        w.data = torch.from_numpy(w_np).to(w.device)

        # 计算扰动图像
        perturbed = image + w

        # tanh变换
        perturbed = torch.tanh(perturbed)

        # 计算损失
        output = model(perturbed.unsqueeze(0))
        target_prob = torch.softmax(output, dim=1)[0, label]

        # L2损失
        l2_loss = torch.norm(w) ** 2

        # 置信度损失
        if targeted:
            loss1 = torch.max(torch.tensor(0.0), target_prob - 0.5)
        else:
            loss1 = torch.max(torch.tensor(0.0), 0.5 - target_prob)

        total_loss = l2_loss + c * loss1

        total_loss.backward()
        optimizer.step()

        if (i + 1) % 20 == 0:
            print(f"  C&W iter {i+1}/{iterations}, loss: {total_loss.item():.4f}")

    return torch.tanh(image + w).detach()
