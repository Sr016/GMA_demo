"""
PGD (Projected Gradient Descent) 攻击实现
标准 FGSM/PGD（参考 Goodfellow et al. 2014, Madry et al. 2017）

核心设计：全程在像素空间 [0,1] 操作
- 扰动和裁剪都在像素空间执行，避免归一化空间非线性截断
- 仅在模型前向传播时转换为归一化空间
- eps/alpha 单位为像素（默认 eps=8 pixels）
"""

import torch
import torch.nn as nn
import numpy as np


def pgd_attack(model: nn.Module,
              image: torch.Tensor,
              label: int,
              original_image: np.ndarray = None,
              eps: float = 8,
              alpha: float = 2,
              steps: int = 1000,
              targeted: bool = False,
              random_init: bool = True,
              seed: int = 42,
              check_attack_every_n_steps: int = 50) -> torch.Tensor:
    """
    PGD攻击

    关键设计：在像素空间 [0,1] 执行所有扰动和裁剪，仅前向传播时转换为归一化空间。
    这确保对抗样本与原始图像在像素级别完全一致（扰动 ≤ eps pixels），
    避免归一化空间的非线性截断导致的视觉失真。

    Args:
        model: 目标模型
        image: 归一化后的图像张量 [C, H, W]（来自 preprocess_image）
        label: 真实标签（非目标）或目标标签（目标攻击）
        original_image: 原始图像像素矩阵（仅保留兼容性）
        eps: 最大扰动范围（像素空间，默认 8 pixels）
        alpha: 每步步长（像素空间，默认 2 pixels）
        steps: 迭代步数
        targeted: 是否为定向攻击
        random_init: 是否使用随机初始化
        seed: 随机种子
        check_attack_every_n_steps: 每隔多少步检查攻击是否成功

    Returns:
        对抗样本 [C, H, W] 归一化张量（与 preprocess_image 输出格式一致）
    """
    model.eval()
    device = next(model.parameters()).device

    # ImageNet 标准化参数
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    # img_tensor 来自 preprocess_image：
    # img_tensor = (pixel/255 - mean) / std
    # 逆归一化到像素空间 [0,1]：
    # pixel/255 = img_tensor * std + mean
    image_pixel = image.to(device) * std + mean  # [C,H,W], [0,1]

    eps_norm = eps / 255.0
    alpha_norm = alpha / 255.0

    print(f"  [DEBUG] PGD eps={eps:.0f} pixels ({eps_norm:.4f} norm), alpha={alpha:.0f} pixels ({alpha_norm:.4f} norm)")

    # 在像素空间初始化扰动
    if random_init:
        torch.manual_seed(seed)
        np.random.seed(seed)
        delta_pixel = torch.empty_like(image_pixel).uniform_(-eps_norm, eps_norm)
        delta_pixel = torch.clamp(delta_pixel, -eps_norm, eps_norm).detach()
    else:
        delta_pixel = torch.zeros_like(image_pixel).detach()

    original_label = label
    label_t = torch.tensor([label], device=device)

    for step in range(steps):
        # 从 detached 像素扰动创建临时叶子节点
        delta_for_grad = delta_pixel.clone().requires_grad_(True)

        # 前向传播：像素空间 -> 归一化空间 -> 模型
        adv_pixel = (image_pixel + delta_for_grad).clamp(0, 1)
        adv_norm = (adv_pixel - mean) / std
        output = model(adv_norm.unsqueeze(0))
        loss = nn.functional.cross_entropy(output, label_t)

        if targeted:
            loss = -loss

        model.zero_grad()
        loss.backward()

        # delta_for_grad.grad = d(loss)/d(pixel_delta) = d(loss)/d(norm) / std
        # 在像素空间取 sign：sign(grad) / std 等价于在归一化空间取 sign 后缩放
        with torch.no_grad():
            # FGSM 更新（像素空间步长）
            delta_pixel = (delta_pixel + alpha_norm * (delta_for_grad.grad / std).sign()).clamp(-eps_norm, eps_norm).detach()

        if (step + 1) % 100 == 0:
            print(f"  PGD step {step+1}/{steps}, loss: {loss.item():.4f}")

        # 检查攻击是否成功
        if (step + 1) % check_attack_every_n_steps == 0:
            adv_final_pixel = (image_pixel + delta_pixel).clamp(0, 1)
            adv_final_norm = (adv_final_pixel - mean) / std
            pred_class, _ = _predict_from_tensor(adv_final_norm.detach(), model)
            if targeted:
                if pred_class == label:
                    print(f"  ✓ 第 {step+1} 步：定向攻击成功! ({original_label} -> {pred_class})")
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

    # 返回像素空间 [0,1]，避免归一化空间被 display 截断
    return adv_final_pixel.detach()


def _predict_from_tensor(img_tensor: torch.Tensor, model: nn.Module):
    """从归一化张量预测类别"""
    with torch.no_grad():
        output = model(img_tensor.unsqueeze(0))
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()
    return pred_class, confidence


def pgd_attack_batch(model: nn.Module,
                     images: torch.Tensor,
                     labels: torch.Tensor,
                     original_images: np.ndarray = None,
                     eps: float = 8,
                     alpha: float = 2,
                     steps: int = 1000,
                     check_attack_every_n_steps: int = 50) -> torch.Tensor:
    """批量PGD攻击"""
    model.eval()
    device = next(model.parameters()).device

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    images_pixel = images * std + mean
    eps_norm = eps / 255.0
    alpha_norm = alpha / 255.0
    delta_pixel = torch.zeros_like(images_pixel).detach()

    for step in range(steps):
        delta_for_grad = delta_pixel.clone().requires_grad_(True)
        adv_pixel = (images_pixel + delta_for_grad).clamp(0, 1)
        adv_norm = (adv_pixel - mean) / std
        outputs = model(adv_norm)
        loss = nn.functional.cross_entropy(outputs, labels.to(device))

        model.zero_grad()
        loss.backward()

        with torch.no_grad():
            delta_pixel = (delta_pixel + alpha_norm * (delta_for_grad.grad / std).sign()).clamp(-eps_norm, eps_norm).detach()

        if (step + 1) % 100 == 0:
            print(f"  PGD batch step {step+1}/{steps}, loss: {loss.item():.4f}")

    adv_final_pixel = (images_pixel + delta_pixel).clamp(0, 1)
    return ((adv_final_pixel - mean) / std).detach()
