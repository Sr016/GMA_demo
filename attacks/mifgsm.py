"""
MI-FGSM (Momentum Iterative FGSM) 攻击实现
参考 source code/MI-FGSM/untarget attack/MIFGSM.py
包含与原代码一致的 con_transform 函数
"""

import torch
import torch.nn as nn
import numpy as np


def con_transform(actual_image_transform_matrix, adversarial_sample_transform_matrix, actual_image_matrix):
    """
    将归一化空间的对抗样本转换回像素空间
    
    Args:
        actual_image_transform_matrix: 原始图像的归一化矩阵 [3, H, W]
        adversarial_sample_transform_matrix: 归一化空间的对抗样本 [3, H, W] (可以是 torch tensor 或 numpy)
        actual_image_matrix: 原始图像像素矩阵 [3, H, W]
    
    Returns:
        像素空间的对抗样本 [3, H, W]
    """
    adv_image = actual_image_matrix.copy()
    
    # 确保是 numpy 数组
    if hasattr(adversarial_sample_transform_matrix, 'cpu'):
        adversarial_sample_transform_matrix = adversarial_sample_transform_matrix.cpu().numpy()
    
    factors = np.array([[0.229, 0.485], [0.224, 0.456], [0.225, 0.406]])
    scales = np.array([255, 255, 255])
    
    for c in range(3):
        actual_transform = actual_image_transform_matrix[c]
        adversarial_transform = adversarial_sample_transform_matrix[c]
        actual_image = actual_image_matrix[c]
        mask_greater = adversarial_transform > actual_transform
        mask_less = adversarial_transform < actual_transform
        mask_equal = adversarial_transform == actual_transform
        adv_image[c] = np.where(mask_greater,
                                np.ceil((adversarial_transform * factors[c][0] + factors[c][1]) * scales[c]),
                                np.where(mask_less,
                                         np.floor((adversarial_transform * factors[c][0] + factors[c][1]) * scales[c]),
                                         np.where(mask_equal, actual_image, adv_image[c])))
    adv_image = np.clip(adv_image, 0, 255)
    return adv_image


def predict_from_rgb_matrices(r_matrix, g_matrix, b_matrix, model):
    """
    从 RGB 矩阵直接预测类别
    
    Args:
        r_matrix, g_matrix, b_matrix: RGB通道矩阵 [H, W]
        model: 分类模型
    
    Returns:
        (预测类别, 类别得分)
    """
    img_array = np.stack([r_matrix, g_matrix, b_matrix], axis=-1).astype(np.uint8)
    from PIL import Image
    img = Image.fromarray(img_array)
    
    from torchvision import transforms
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    img_tensor = data_transform(img).unsqueeze(0).to(next(model.parameters()).device)
    
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
    
    return pred_class, output[0, pred_class].item()


def mifgsm_attack(model: nn.Module,
                  image: torch.Tensor,
                  label: int,
                  original_image: np.ndarray = None,
                  eps: float = 8/255 * (2.4285 + 2.0357),
                  alpha: float = 0.001,
                  steps: int = 1000,
                  decay: float = 1.0,
                  targeted: bool = False,
                  check_attack_every_n_steps: int = 50) -> torch.Tensor:
    """
    MI-FGSM攻击实现 - 与原论文代码逻辑一致

    Args:
        model: 目标模型
        image: 输入图像 [C, H, W]
        label: 真实/目标标签
        original_image: 原始图像像素矩阵 [3, H, W]
        eps: 最大扰动范围（归一化空间）
        alpha: 每步步长
        steps: 迭代步数
        decay: 动量衰减因子
        targeted: 是否为定向攻击
        check_attack_every_n_steps: 每隔多少步检查攻击是否成功

    Returns:
        对抗样本 [C, H, W] 归一化张量
    """
    model.eval()
    device = next(model.parameters()).device

    adv = image.clone().detach().to(device)
    momentum = torch.zeros_like(adv)

    # 计算原始图像的归一化矩阵
    if original_image is not None:
        actual_image_transform_matrix = np.zeros((3, 224, 224), dtype=np.float64)
        actual_image_transform_matrix[0] = ((original_image[0] / 255) - 0.485) / 0.229
        actual_image_transform_matrix[1] = ((original_image[1] / 255) - 0.456) / 0.224
        actual_image_transform_matrix[2] = ((original_image[2] / 255) - 0.406) / 0.225
    else:
        # 从输入张量估算
        img_np = (image.cpu().numpy() * np.array([0.229, 0.224, 0.225])[:, None, None] + 
                  np.array([0.485, 0.456, 0.406])[:, None, None]) * 255
        original_image = np.zeros((3, 224, 224), dtype=np.float64)
        for c in range(3):
            original_image[c] = img_np[c]
        
        actual_image_transform_matrix = np.zeros((3, 224, 224), dtype=np.float64)
        actual_image_transform_matrix[0] = ((original_image[0] / 255) - 0.485) / 0.229
        actual_image_transform_matrix[1] = ((original_image[1] / 255) - 0.456) / 0.224
        actual_image_transform_matrix[2] = ((original_image[2] / 255) - 0.406) / 0.225

    original_label = label

    for step in range(steps):
        adv.requires_grad_(True)
        output = model(adv.unsqueeze(0))
        loss = nn.functional.cross_entropy(output, torch.tensor([label]).to(device))

        if targeted:
            loss = -loss

        model.zero_grad()
        loss.backward()

        # 计算梯度并归一化
        grad = adv.grad.contiguous()
        grad_flat = grad.view(grad.numel())
        grad_norm = torch.norm(grad_flat, p=1)
        grad_normalized = grad / (grad_norm + 1e-8)

        # 动量累积
        momentum = decay * momentum + grad_normalized

        # 更新对抗样本
        with torch.no_grad():
            adv = adv + alpha * torch.sign(momentum)
            delta = torch.clamp(adv - image, -eps, eps)
            adv = torch.clamp(image + delta, 0, 1)

        if (step + 1) % 100 == 0:
            print(f"  MI-FGSM step {step+1}/{steps}, loss: {loss.item():.4f}")

        # 每隔一定步数检查攻击是否成功
        if (step + 1) % check_attack_every_n_steps == 0:
            adv_np = adv.cpu().numpy()
            adv_image = con_transform(actual_image_transform_matrix, adv_np, original_image)
            pred_class, _ = predict_from_rgb_matrices(adv_image[0], adv_image[1], adv_image[2], model)
            
            if targeted:
                if pred_class == label:
                    print(f"  ✓ 第 {step+1} 步：定向攻击成功!")
                    return torch.from_numpy(adv_image / 255.0).float()
            else:
                if pred_class != original_label:
                    print(f"  ✓ 第 {step+1} 步：非定向攻击成功! ({original_label} -> {pred_class})")
                    return torch.from_numpy(adv_image / 255.0).float()

    # 最终检查
    adv_np = adv.cpu().numpy()
    adv_image = con_transform(actual_image_transform_matrix, adv_np, original_image)
    pred_class, _ = predict_from_rgb_matrices(adv_image[0], adv_image[1], adv_image[2], model)
    
    if targeted:
        attack_success = (pred_class == label)
    else:
        attack_success = (pred_class != original_label)
    
    if attack_success:
        print(f"  ✓ 攻击成功: {original_label} -> {pred_class}")
    else:
        print(f"  ✗ 攻击失败，仍为类别 {pred_class}")

    # con_transform 返回 [3, H, W] 格式，直接转换为张量返回
    return torch.from_numpy(adv_image / 255.0).float()
