"""
模型加载与预处理模块
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np


def load_model(model_name: str = 'alexnet',
               num_classes: int = 1000,
               weights_path: str = None) -> nn.Module:
    """
    加载预训练模型

    Args:
        model_name: 模型名称 ('alexnet', 'vgg16', 'resnet50' 等)
        num_classes: 类别数
        weights_path: 权重文件路径（可选）

    Returns:
        加载的模型
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_name == 'alexnet':
        weights = models.AlexNet_Weights.DEFAULT if not weights_path else None
        model = models.alexnet(weights=weights)
        if weights_path:
            model = models.alexnet(weights=None)
            model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'vgg16':
        weights = models.VGG16_Weights.DEFAULT if not weights_path else None
        model = models.vgg16(weights=weights)
        if weights_path:
            model = models.vgg16(weights=None)
            model.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == 'resnet50':
        weights = models.ResNet50_Weights.DEFAULT if not weights_path else None
        model = models.resnet50(weights=weights)
        if weights_path:
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(2048, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # 加载权重
    if weights_path:
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            print(f"  ✓ 从 {weights_path} 加载模型权重")
        except Exception as e:
            print(f"  ⚠ 无法加载权重: {e}，使用随机初始化")

    model = model.to(device)
    model.eval()

    return model


# ImageNet标准预处理
def get_imagenet_transform() -> transforms.Compose:
    """获取ImageNet标准预处理流程"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """
    预处理单张图像

    Args:
        image: PIL图像

    Returns:
        张量格式 [C, H, W]
    """
    transform = get_imagenet_transform()
    tensor = transform(image)
    return tensor


def load_image(image_path: str) -> Image.Image:
    """加载图像"""
    return Image.open(image_path).convert('RGB')


def predict(model: nn.Module, image_tensor: torch.Tensor) -> Tuple[int, float]:
    """
    模型预测

    Args:
        model: 模型
        image_tensor: 图像张量

    Returns:
        (预测类别, 置信度)
    """
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(device))
        probs = torch.softmax(output, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_class].item()

    return pred_class, confidence


def load_class_labels(index_path: str) -> Dict:
    """
    加载类别标签

    Args:
        index_path: ImageNet类别索引JSON文件路径

    Returns:
        类别字典
    """
    import json
    with open(index_path, 'r') as f:
        class_idx = json.load(f)

    return class_idx
