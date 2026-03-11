"""
MNIST 手写数字识别 - 增强版训练
================================

【改进点】
1. 数据增强：旋转、缩放、平移、噪声、弹性变形
2. 更强模型：更深网络 + BatchNorm + Dropout
3. 更好训练策略：学习率调度 + 更多轮数

【运行方式】
    python train_enhanced.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
import random
import numpy as np

# ==================== 配置 ====================
DATA_DIR = Path("data")
MODEL_PATH = Path("mnist_cnn_enhanced.pt")
VIS_OUTPUT = Path("mnist_predictions_enhanced.png")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 训练参数
BATCH_SIZE = 128
EPOCHS = 15  # 更多训练轮数
LEARNING_RATE = 1e-3


# ==================== 自定义数据增强 Dataset ====================
class AugmentedMNIST(datasets.MNIST):
    """增强版 MNIST 数据集，运行时动态增强"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def __getitem__(self, idx):
        img, label = super().__getitem__(idx)
        
        # 转换为可编辑格式
        img = img.clone()
        
        # 1. 随机旋转 (-15 到 +15 度)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            img = TF.rotate(img, angle, fill=0)
        
        # 2. 随机仿射变换（平移、缩放）
        if random.random() > 0.5:
            # 平移：随机移动 -2 到 +2 像素
            translate = (random.randint(-2, 2), random.randint(-2, 2))
            # 缩放：0.9 到 1.1 倍
            scale = random.uniform(0.9, 1.1)
            # shear 设为 0
            img = TF.affine(img, angle=0, translate=translate, scale=scale, shear=0, fill=0)
        
        # 3. 随机噪声（非常轻微）
        if random.random() > 0.7:
            noise = torch.randn_like(img) * 0.03
            img = torch.clamp(img + noise, 0, 1)
        
        # 4. 随机弹性变形（轻微）
        if random.random() > 0.8:
            # 简单的随机模糊模拟弹性效果
            img = TF.gaussian_blur(img, kernel_size=3, sigma=random.uniform(0.1, 0.3))
        
        return img, label


# ==================== 增强版模型 ====================
class EnhancedCNN(nn.Module):
    """
    增强版卷积神经网络
    
    【改进】
    - 3个卷积块（更深）
    - BatchNorm 批归一化（加速收敛）
    - Dropout 正则化（防止过拟合）
    - 更大的全连接层
    """
    
    def __init__(self) -> None:
        super().__init__()
        
        # 第一个卷积块: 1 -> 32 通道
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28 -> 14
            nn.Dropout2d(0.25),
        )
        
        # 第二个卷积块: 32 -> 64 通道
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14 -> 7
            nn.Dropout2d(0.25),
        )
        
        # 第三个卷积块: 64 -> 128 通道
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7 -> 3 (或用自适应池化)
            nn.AdaptiveAvgPool2d((3, 3)),  # 确保输出是 3x3
            nn.Dropout2d(0.25),
        )
        
        # 全连接分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x


# ==================== 数据加载 ====================
def get_dataloaders(batch_size: int = BATCH_SIZE):
    """加载 MNIST 数据集（训练集使用增强）"""
    
    # 基础转换（测试集不需要增强）
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # 训练集：基础转换 + 数据集包装类
    train_dataset = AugmentedMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=base_transform
    )
    
    # 测试集：不需要增强
    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=base_transform
    )
    
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(test_dataset, batch_size=batch_size, num_workers=2),
    )


# ==================== 训练 ====================
def train_model(model: nn.Module, train_loader: DataLoader, epochs: int = EPOCHS):
    """训练模型，带学习率调度"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    # 学习率调度：余弦退火
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.to(DEVICE)
    
    for epoch in range(1, epochs + 1):
        model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        scheduler.step()
        
        avg_loss = running_loss / total
        acc = correct / total * 100
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:2d}/{epochs}: loss={avg_loss:.4f}, acc={acc:.2f}%, lr={lr:.6f}")


# ==================== 评估 ====================
def evaluate(model: nn.Module, test_loader: DataLoader) -> float:
    """评估模型准确率"""
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    acc = correct / total * 100
    print(f"测试集准确率: {acc:.2f}%")
    return acc


# ==================== 可视化 ====================
def visualize_predictions(model: nn.Module, test_loader: DataLoader, save_path: Path):
    """可视化预测结果"""
    model.eval()
    
    images, labels = next(iter(test_loader))
    images = images[:16].to(DEVICE)
    labels = labels[:16]
    
    with torch.no_grad():
        preds = model(images).argmax(dim=1).cpu()
    
    images = images.cpu()
    
    cols = 4
    rows = 4
    plt.figure(figsize=(cols * 2.2, rows * 2.2))
    
    for idx in range(16):
        plt.subplot(rows, cols, idx + 1)
        plt.imshow(images[idx].squeeze(), cmap="gray")
        color = "green" if preds[idx] == labels[idx] else "red"
        plt.title(f"label={labels[idx]}\npred={preds[idx]}", color=color)
        plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"可视化结果已保存至 {save_path.resolve()}")


# ==================== 保存/加载 ====================
def save_model(model: nn.Module, path: Path = MODEL_PATH):
    torch.save(model.state_dict(), path)
    print(f"模型已保存至 {path.resolve()}")


def load_model(path: Path = MODEL_PATH) -> nn.Module:
    model = EnhancedCNN()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print(f"模型已从 {path.resolve()} 加载")
    return model


# ==================== 主程序 ====================
if __name__ == "__main__":
    print(f"使用设备: {DEVICE}")
    print(f"训练参数: batch_size={BATCH_SIZE}, epochs={EPOCHS}, lr={LEARNING_RATE}")
    print("=" * 60)
    
    # 加载数据
    train_loader, test_loader = get_dataloaders()
    print(f"训练集: {len(train_loader.dataset)} 张图片")
    print(f"测试集: {len(test_loader.dataset)} 张图片")
    
    # 创建模型
    model = EnhancedCNN()
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练
    print("\n开始训练...")
    train_model(model, train_loader, epochs=EPOCHS)
    
    # 评估
    acc = evaluate(model, test_loader)
    
    # 可视化
    visualize_predictions(model, test_loader, VIS_OUTPUT)
    
    # 保存
    save_model(model, MODEL_PATH)
    
    print(f"\n训练完成！最终准确率: {acc:.2f}%")
