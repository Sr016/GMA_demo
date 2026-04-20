"""
C&W (Carlini & Wagner) 攻击实现
标准 C&W L2 攻击（参考 Carlini & Wagner 2016）

输入输出均为像素空间张量 [0,1]（与 PGD/MI-FGSM 一致）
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
    C&W L2 攻击

    Args:
        model: 目标模型
        image: 归一化后的图像张量 [C, H, W]（来自 preprocess_image）
        label: 真实/目标标签
        c: 置信度参数
        iterations: 迭代次数
        learning_rate: 学习率
        targeted: 是否为定向攻击

    Returns:
        对抗样本 [C, H, W] 像素空间张量 [0,1]
    """
    model.eval()
    device = next(model.parameters()).device

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    # 转换到像素空间 [0, 1]
    image_pixel = image.to(device) * std + mean

    # reparameterization: x = 0.5*(tanh(w) + 1) ∈ [0, 1]
    w0 = torch.atanh((image_pixel * 2 - 1).clamp(-0.999, 0.999))
    w = w0.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([w], lr=learning_rate)

    original_label = label
    label_t = torch.tensor([label], device=device)
    kappa = 0  # 置信度裕度

    for i in range(iterations):
        optimizer.zero_grad()

        # pixel space [0, 1]
        adv_pixel = 0.5 * (torch.tanh(w) + 1)

        # 归一化后送入模型
        adv_norm = (adv_pixel - mean) / std
        output = model(adv_norm.unsqueeze(0))  # logits [1, 1000]

        # C&W 损失函数
        # 非定向：压低原始类 logit -> relu(Z[orig] - max_{j≠orig} Z[j] + κ)
        #   loss1 > 0 时原始类仍是第一，需要优化
        #   loss1 = 0 时攻击成功（其他类 > 原始类）
        # 定向：提升目标类 logit -> relu(max_{j≠target} Z[j] - Z[target] + κ)
        real = output[0, original_label]
        other = output[0].clone()
        other[original_label] = float('-inf')
        other_max = other.max()

        if targeted:
            # 定向：增大目标类 logit（使目标类成为最高）
            # f = max_{j≠target} Z[j] - Z[target]，f < 0 表示目标类最强
            f = other_max - real
            loss1 = torch.relu(f + kappa)  # relu(other - real + κ)
        else:
            # 非定向：压低原始类 logit
            # f = Z[orig] - max_{j≠orig} Z[j]，f < 0 表示其他类已超过原类
            f = real - other_max
            loss1 = torch.relu(f + kappa)  # relu(real - other + κ)

        # L2 距离（像素空间）
        l2_loss = torch.sum((adv_pixel - image_pixel) ** 2)

        total_loss = l2_loss + c * loss1
        total_loss.backward()
        optimizer.step()

        if (i + 1) % 20 == 0:
            print(f"  C&W iter {i+1}/{iterations}, loss: {total_loss.item():.4f}")

    # 最终结果
    with torch.no_grad():
        adv_pixel = 0.5 * (torch.tanh(w) + 1)
        adv_norm = (adv_pixel - mean) / std
        output = model(adv_norm.unsqueeze(0))
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

    if targeted:
        attack_success = (pred_class == label)
    else:
        attack_success = (pred_class != original_label)

    if attack_success:
        print(f"    攻击成功: {original_label} -> {pred_class} (置信度: {confidence:.4f})")
    else:
        print(f"    攻击失败，仍为类别 {pred_class} (置信度: {confidence:.4f})")

    return adv_pixel.detach()
