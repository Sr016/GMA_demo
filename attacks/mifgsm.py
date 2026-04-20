"""
MI-FGSM (Momentum Iterative FGSM) 攻击实现
与 PGD 一致的像素空间操作框架
eps/alpha 单位为像素（默认 eps=8 pixels）
"""

import torch
import torch.nn as nn
import numpy as np


def mifgsm_attack(model: nn.Module,
                  image: torch.Tensor,
                  label: int,
                  original_image: np.ndarray = None,
                  eps: float = 8,
                  alpha: float = 2,
                  steps: int = 1000,
                  decay: float = 1.0,
                  targeted: bool = False,
                  check_attack_every_n_steps: int = 50) -> torch.Tensor:
    """
    MI-FGSM攻击（标准实现）

    在像素空间 [0,1] 执行所有扰动和裁剪，仅前向传播时转换为归一化空间。

    Args:
        model: 目标模型
        image: 归一化后的图像张量 [C, H, W]（来自 preprocess_image）
        label: 真实/目标标签
        original_image: 原始图像像素矩阵（仅保留兼容性）
        eps: 最大扰动范围（像素空间，默认 8 pixels）
        alpha: 每步步长（像素空间，默认 2 pixels）
        steps: 迭代步数
        decay: 动量衰减因子
        targeted: 是否为定向攻击
        check_attack_every_n_steps: 每隔多少步检查攻击是否成功

    Returns:
        对抗样本 [C, H, W] 像素空间张量 [0,1]
    """
    model.eval()
    device = next(model.parameters()).device

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    # 转换到像素空间 [0, 1]
    image_pixel = image.to(device) * std + mean

    eps_norm = eps / 255.0
    alpha_norm = alpha / 255.0

    # 初始化像素空间扰动和动量
    delta_pixel = torch.zeros_like(image_pixel).detach()
    momentum = torch.zeros_like(image_pixel)

    original_label = label
    label_t = torch.tensor([label], device=device)

    for step in range(steps):
        delta_for_grad = delta_pixel.clone().requires_grad_(True)

        # 前向传播
        adv_pixel = (image_pixel + delta_for_grad).clamp(0, 1)
        adv_norm = (adv_pixel - mean) / std
        output = model(adv_norm.unsqueeze(0))
        loss = nn.functional.cross_entropy(output, label_t)

        if targeted:
            loss = -loss

        model.zero_grad()
        loss.backward()

        # delta_for_grad.grad = d(loss)/d(pixel_delta) = d(loss)/d(norm) / std
        grad_pixel = delta_for_grad.grad.contiguous()
        grad_flat = grad_pixel.view(-1)
        grad_norm_val = torch.norm(grad_flat, p=1) + 1e-8
        grad_normalized = grad_pixel / grad_norm_val

        # 动量累积
        momentum = decay * momentum + grad_normalized

        # FGSM 更新（像素空间）
        with torch.no_grad():
            delta_pixel = (delta_pixel + alpha_norm * (momentum / std).sign()).clamp(-eps_norm, eps_norm).detach()

        if (step + 1) % 100 == 0:
            print(f"  MI-FGSM step {step+1}/{steps}, loss: {loss.item():.4f}")

        # 检查攻击是否成功
        if (step + 1) % check_attack_every_n_steps == 0:
            adv_final_pixel = (image_pixel + delta_pixel).clamp(0, 1)
            adv_final_norm = (adv_final_pixel - mean) / std
            pred_class, _ = _predict_from_tensor(adv_final_norm.detach(), model)
            if targeted:
                if pred_class == label:
                    print(f"  ✓ 第 {step+1} 步：定向攻击成功!")
                    return adv_final_pixel.detach()
            else:
                if pred_class != original_label:
                    print(f"  ✓ 第 {step+1} 步：非定向攻击成功! ({original_label} -> {pred_class})")
                    return adv_final_pixel.detach()

    # 最终检查
    adv_final_pixel = (image_pixel + delta_pixel).clamp(0, 1)
    adv_final_norm = (adv_final_pixel - mean) / std
    pred_class, _ = _predict_from_tensor(adv_final_norm.detach(), model)
    if targeted:
        attack_success = (pred_class == label)
    else:
        attack_success = (pred_class != original_label)

    if attack_success:
        print(f"  ✓ 攻击成功: {original_label} -> {pred_class}")
    else:
        print(f"  ✗ 攻击失败，仍为类别 {pred_class}")

    return adv_final_pixel.detach()


def _predict_from_tensor(img_tensor: torch.Tensor, model: nn.Module):
    """从归一化张量预测类别"""
    with torch.no_grad():
        output = model(img_tensor.unsqueeze(0))
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    return pred_class, confidence
