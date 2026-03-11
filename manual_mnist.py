"""
MNIST 手写数字识别 - 深度学习入门完整教程
============================================

本文件展示了一个完整的深度学习流程：
1. 数据加载 → 2. 模型定义 → 3. 训练 → 4. 评估 → 5. 预测

【核心概念 - 大模型调用的本质】
─────────────────────────────────────────────────────────────────────
当你调用一个大模型（如 GPT、Claude）时，本质上发生了什么？

  ┌─────────────────────────────────────────────────────────────────┐
  │  用户请求 ──▶  [输入数据] ──▶  [模型文件 .pt/.pth] ──▶ [输出结果]  │
  └─────────────────────────────────────────────────────────────────┘
  
  • 输入数据：可能是文字、图片、声音（需要转换为张量 Tensor）
  • 模型文件：训练好的神经网络权重（.pt 文件），相当于一个"超级函数"
  • 输出结果：模型对输入的"理解"和"预测"

本示例中：
  • 输入：一张 28×28 的灰度图片（手写数字）
  • 模型：一个 CNN 神经网络（MnistCNN）
  • 输出：0-9 这10个数字的概率分布

这就像调用 API 一样：
  API 调用:  user_input ──▶  openai_model ──▶  response
  本地调用: image_tensor ──▶  MnistCNN.pt ──▶  prediction
─────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

# ============================================================
# 第一部分：导入必要的库
# ============================================================
# matplotlib: 用于可视化（绘图）
# torch: PyTorch 深度学习框架
# torchvision: PyTorch 的视觉工具库（包含数据集、模型等）

import matplotlib
matplotlib.use("Agg")  # 服务器/终端环境下确保可视化正常保存
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ============================================================
# 第二部分：配置参数
# ============================================================
# 这些都是可调整的超参数

DATA_DIR = Path("data")           # 数据保存目录（首次运行会自动下载）
VIS_OUTPUT = Path("mnist_predictions.png")  # 可视化结果保存路径
MODEL_PATH = Path("mnist_cnn.pt")  # 模型权重保存路径（.pt = PyTorch）

# DEVICE: 选择运行设备
#   - 如果有 NVIDIA 显卡（CUDA），使用 GPU 计算（快很多）
#   - 否则使用 CPU
# 【大模型调用提示】：实际调用大模型时，GPU 显存大小决定了能处理多大的模型
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 第三部分：定义神经网络模型
# ============================================================

class MnistCNN(nn.Module):
    """两层卷积 + 全连接的轻量卷积神经网络（CNN）。
    
    【模型结构可视化】
    ┌─────────────────────────────────────────────────────────────────┐
    │  输入图片 (1×28×28)                                              │
    │       │                                                         │
    │       ▼                                                         │
    │  Conv2d(1→32) + ReLU + MaxPool2d  ──▶ 特征提取层1               │
    │       │              (32×14×14)                                 │
    │       ▼                                                         │
    │  Conv2d(32→64) + ReLU + MaxPool2d ──▶ 特征提取层2               │
    │       │              (64×7×7)                                   │
    │       ▼                                                         │
    │  Flatten ──▶ 展平为 1D 向量 (64×7×7 = 3136)                      │
    │       ▼                                                         │
    │  Linear(3136→128) + ReLU ──▶ 全连接层1                          │
    │       ▼                                                         │
    │  Linear(128→10) ──▶ 输出层（10个数字的得分）                     │
    └─────────────────────────────────────────────────────────────────┘
    
    【类比理解】
    • Conv2d（卷积层）：像人的眼睛，逐行扫描图片，提取"特征"
    • ReLU：激活函数，给模型引入"非线性"，让它能学习复杂模式
    • MaxPool2d：降维，减少计算量，保留重要信息
    • Linear（全连接层）：把提取的特征"总结"成最终答案
    
    【大模型调用本质】
    这个类的 forward() 方法就是"模型推理"函数：
    - 输入: torch.Tensor (图片张量)
    - 输出: torch.Tensor (10个数字的得分/概率)
    """
    
    def __init__(self) -> None:
        super().__init__()  # 调用父类 nn.Module 的初始化
        
        # ===== 特征提取层 (Features) =====
        # 负责从图片中提取有用的特征
        self.features = nn.Sequential(
            # 第一个卷积层
            # in_channels=1: 输入是灰度图（1个通道）
            # out_channels=32: 输出32个特征图（每个通道提取一种特征）
            # kernel_size=3: 卷积核大小 3×3
            # padding=1: 保持图片大小不变
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),  # 激活函数：max(0, x)，去除负值
            
            # 池化层：将图片缩小一半 (28→14)
            nn.MaxPool2d(2),
            
            # 第二个卷积层：提取更高级的特征
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            
            # 池化层：再次缩小 (14→7)
            nn.MaxPool2d(2),
        )
        
        # ===== 分类器 (Classifier) =====
        # 负责根据提取的特征进行分类
        self.classifier = nn.Sequential(
            # Flatten: 将 (64, 7, 7) 展平为 (64*7*7,) = (3136,)
            nn.Flatten(),
            
            # 第一个全连接层
            # 输入: 3136 维特征向量
            # 输出: 128 维向量（抽象特征）
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            
            # 输出层：10个数字的得分
            # 【注意】：这里直接输出"得分"（logits），不是概率
            # 概率需要通过 softmax 转换（训练时 CrossEntropyLoss 会自动做）
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：输入图片 → 输出预测结果

        
        
        参数:
            x: 输入张量，形状为 (batch_size, 1, 28, 28)
               - batch_size: 一批有多少张图片
               - 1: 灰度图通道数
               - 28×28: 图片像素
        
        返回:
            预测结果，形状为 (batch_size, 10)
            - 每张图片对应10个数字的得分（logits）
        
        【大模型调用示例】
        假设 batch_size=4:
            输入: torch.randn(4, 1, 28, 28)  # 4张随机图片
            输出: torch.randn(4, 10)          # 4行预测结果
                 
                 第1行: [-2.1, 5.3, -0.8, ...] 表示图片0的预测
                 第2行: [3.2, -1.5, 0.2, ...] 表示图片1的预测
                 ...
        """
        x = self.features(x)      # 特征提取
        x = self.classifier(x)    # 分类
        return x


# ============================================================
# 第四部分：数据加载
# ============================================================

def get_dataloaders(batch_size: int = 128) -> tuple[DataLoader, DataLoader]:
    """
    加载 MNIST 数据集并创建数据迭代器
    
    【MNIST 数据集】
    • 包含 60,000 张训练图片 + 10,000 张测试图片
    • 每张图片是 28×28 的灰度手写数字（0-9）
    • 常用于深度学习入门
    
    【数据预处理 transform】
    transforms.Compose([...]) 组合多个预处理步骤：
        1. ToTensor(): 将 PIL 图片转换为 PyTorch 张量
                        同时自动归一化到 [0, 1]
        2. Normalize((0.1307,), (0.3081,)):
                        标准化（减均值，除标准差）
                        使数据分布更均匀，帮助模型训练
    
    参数:
        batch_size: 每批加载的图片数量
                   【大模型调用提示】：batch_size 类似于"并发数"，
                   越大处理越快，但占用内存越多
    
    返回:
        (train_loader, test_loader): 训练和测试数据迭代器
    """
    transform = transforms.Compose(
        [
            # 转换为张量 + 归一化到 [0, 1]
            transforms.ToTensor(),
            # 标准化：减 0.1307，除 0.3081（MNIST 的均值和标准差）
            transforms.Normalize((0.1307,), (0.3081,))
        ]
    )
    
    # 加载训练集（60,000张图）
    train_dataset = datasets.MNIST(
        root=DATA_DIR,      # 数据保存路径
        train=True,         # True=训练集，False=测试集
        download=True,      # 如果不存在，自动从网络下载
        transform=transform
    )
    
    # 加载测试集（10,000张图）
    test_dataset = datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )
    
    # DataLoader：数据迭代器，按批次加载数据
    # shuffle=True: 训练时打乱数据，增加随机性
    # num_workers=2: 使用2个子进程并行加载（更快）
    return (
        DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=2
        ),
        DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            num_workers=2
        ),
    )


# ============================================================
# 第五部分：模型训练
# ============================================================

def train(model: MnistCNN, train_loader: DataLoader, epochs: int = 3) -> None:
    """
    训练神经网络模型
    
    【训练流程（核心循环）】
    ┌─────────────────────────────────────────────────────────────────┐
    │  for each epoch (轮次):                                         │
    │      for each batch (每批图片):                                  │
    │          1. 前向传播：model(images) → predictions               │
    │          2. 计算损失：loss = criterion(predictions, labels)     │
    │          3. 反向传播：loss.backward()                           │
    │          4. 更新权重：optimizer.step()                          │
    └─────────────────────────────────────────────────────────────────┘
    
    参数:
        model: 要训练的神经网络
        train_loader: 训练数据迭代器
        epochs: 训练轮数（完整遍历一次数据集 = 1 epoch）
               【大模型训练提示】：训练一个大模型需要数百到数千个 epochs
    """
    # 损失函数：CrossEntropyLoss（交叉熵损失）
    # 【通俗理解】：衡量预测结果与真实答案的"差距"
    # 预测越准确，loss 越接近 0
    criterion = nn.CrossEntropyLoss()
    
    # 优化器：Adam（自适应矩估计）
    # 【作用】：根据梯度更新模型参数，像"调参"一样逐步改进模型
    # lr=1e-3: 学习率，控制每一步调整的幅度
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # 将模型移到指定设备（GPU 或 CPU）
    model.to(DEVICE)
    
    # 训练循环
    for epoch in range(1, epochs + 1):
        model.train()  # 设置为训练模式（启用 dropout、batch norm 等）
        
        running_loss = 0.0  # 累计损失
        correct = 0         # 正确预测数
        total = 0           # 总图片数
        
        # 遍历每一批数据
        for images, labels in train_loader:
            # 将数据移到设备上（GPU/CPU）
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # ===== 训练步骤 =====
            
            # 1. 清零梯度（重要！否则梯度会累积）
            optimizer.zero_grad()
            
            # 2. 前向传播：输入图片 → 获取预测结果
            # 【大模型调用】：这里就是"调用模型"的核心！
            #   images: 输入（张量）
            #   outputs: 输出（预测得分）
            outputs = model(images)
            
            # 3. 计算损失：比较预测结果和真实标签
            loss = criterion(outputs, labels)
            
            # 4. 反向传播：计算梯度
            # 【原理】：告诉模型"往哪个方向调整能减少错误"
            loss.backward()
            
            # 5. 更新权重：根据梯度调整模型参数
            optimizer.step()
            
            # ===== 统计信息 =====
            running_loss += loss.item() * images.size(0)
            
            # 预测：取得分最高的类别作为预测结果
            # argmax(dim=1): 返回每行最大值的索引（0-9）
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        # 打印本轮结果
        avg_loss = running_loss / total
        acc = correct / total * 100
        print(f"Epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.2f}%")


# ============================================================
# 第六部分：模型评估
# ============================================================

def evaluate(model: MnistCNN, test_loader: DataLoader) -> float:
    """
    在测试集上评估模型准确率
    
    【评估模式】
    • 不需要计算梯度（节省内存和计算资源）
    • 使用 torch.no_grad() 包裹
    
    参数:
        model: 训练好的模型
        test_loader: 测试数据
    
    返回:
        测试集准确率（百分比）
    """
    model.eval()  # 设置为评估模式
    
    correct = 0
    total = 0
    
    # 不计算梯度（评估时不需要）
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # 前向传播获取预测
            # 【大模型调用】：这就是所谓的"推理"（inference）
            outputs = model(images)
            
            # 取预测类别
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    acc = correct / total * 100
    print(f"测试集准确率: {acc:.2f}%")
    return acc


# ============================================================
# 第七部分：可视化预测结果
# ============================================================

def visualize_predictions(
    model: MnistCNN,
    data_loader: DataLoader,
    save_path: Path = VIS_OUTPUT,
    num_images: int = 16,
) -> None:
    """
    可视化模型的预测效果
    
    【大模型调用展示】
    这里演示了如何"调用"模型进行预测：
    1. 从数据加载器获取一批图片
    2. 传给模型获取预测结果（model(images)）
    3. 解析预测结果（argmax 获取类别）
    """
    model.eval()  # 评估模式
    
    # 获取一批图片
    images, labels = next(iter(data_loader))
    
    # 取前 num_images 张
    images = images[:num_images].to(DEVICE)
    labels = labels[:num_images]
    
    # 预测（不需要梯度）
    with torch.no_grad():
        # 【核心调用】：model(images) 就是大模型的"推理调用"
        # 输入: (16, 1, 28, 28) 的图片张量
        # 输出: (16, 10) 的预测得分
        preds = model(images).argmax(dim=1).cpu()
    
    images = images.cpu()  # 移回 CPU 用于绘图
    
    # 绘图
    cols = 4
    rows = (num_images + cols - 1) // cols
    plt.figure(figsize=(cols * 2.2, rows * 2.2))
    
    for idx in range(num_images):
        plt.subplot(rows, cols, idx + 1)
        # 去掉通道维度，显示灰度图
        plt.imshow(images[idx].squeeze(), cmap="gray")
        # 显示真实标签和预测结果
        plt.title(f"label={labels[idx]}\npred={preds[idx]}")
        plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"可视化结果已保存至 {save_path.resolve()}")


# ============================================================
# 第八部分：模型保存与加载（.pt 文件复用）
# ============================================================

def save_model(model: MnistCNN, path: Path = MODEL_PATH) -> None:
    """
    保存模型权重到 .pt 文件
    
    【.pt 文件的本质】
    .pt（PyTorch）文件就是模型的"记忆"：
    • 包含了所有神经网络的权重参数
    • 类似于一个"训练好的函数"
    • 可以被重复加载和使用
    
    【大模型调用】
    当你使用 GPT、Claude 等大模型时：
    • 服务器后台加载了模型文件（类似 .pt）
    • 你的输入被传递给模型
    • 模型输出预测结果
    
    参数:
        model: 要保存的模型
        path: 保存路径（.pt 或 .pth 后缀）
    """
    # 保存模型的所有参数（state_dict = 状态字典）
    torch.save(model.state_dict(), path)
    print(f"模型已保存至 {path.resolve()}")


def load_model(path: Path = MODEL_PATH) -> MnistCNN:
    """
    从 .pt 文件加载模型权重
    
    【使用场景】
    1. 加载预训练模型进行推理（不需要重新训练）
    2. 继续训练（从保存的点继续）
    3. 模型部署（上线服务）
    
    【大模型复现】
    加载模型后，就可以像调用函数一样使用它：
        loaded_model(input_data) → output_prediction
    
    参数:
        path: 模型文件路径
    
    返回:
        加载了权重的模型对象
    """
    # 创建模型结构
    model = MnistCNN()
    
    # 加载权重
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    
    # 移到设备上
    model.to(DEVICE)
    
    # 设置为评估模式
    model.eval()
    
    print(f"模型已从 {path.resolve()} 加载")
    return model


def predict_single_image(
    model: MnistCNN, 
    image_tensor: torch.Tensor
) -> tuple[int, torch.Tensor]:
    """
    预测单张图片（演示模型调用的标准方式）
    
    【大模型调用范式】
    这就是调用大模型的标准流程：
    1. 准备输入（预处理）
    2. 传入模型获取输出
    3. 解析输出（后处理）
    
    参数:
        model: 加载的模型
        image_tensor: 单张图片的张量，形状 (1, 1, 28, 28)
                     【注意】：需要 batch 维度
    
    返回:
        (预测类别, 原始输出 logits)
    """
    model.eval()  # 评估模式
    
    # 确保输入在正确的设备上
    image_tensor = image_tensor.to(DEVICE)
    
    with torch.no_grad():
        # 【核心调用】：这就是大模型的"推理调用"
        # 输入: (1, 1, 28, 28)
        # 输出: (1, 10) 的得分
        output = model(image_tensor)
        
        # 获取预测类别（得分最高的索引）
        predicted_class = output.argmax(dim=1).item()
        
        # 可选：计算概率分布（softmax）
        probabilities = torch.softmax(output, dim=1)
    
    return predicted_class, probabilities


# ============================================================
# 第九部分：完整流程
# ============================================================

def run_pipeline(epochs: int = 3,  batch_size: int = 128) -> None:
    """
    运行完整的训练-评估流程
    
    【流程概述】
    1. 检查/加载已训练的模型（或训练新模型）
    2. 训练模型（可选）
    3. 评估模型
    4. 可视化结果
    5. 保存模型供后续使用
    """
    print(f"使用设备: {DEVICE}")
    
    # 1. 获取数据
    train_loader, test_loader = get_dataloaders(batch_size=batch_size)
    
    # 2. 创建模型
    model = MnistCNN()
    
    # ===== 训练 =====
    # 【实际使用中】：如果已有模型，可以直接加载，跳过训练
    # model = load_model(MODEL_PATH)
    train(model, train_loader, epochs=epochs)
    
    # 3. 评估
    evaluate(model, test_loader)
    
    # 4. 可视化
    visualize_predictions(model, test_loader)
    
    # 5. 保存模型（供后续复用）
    save_model(model, MODEL_PATH)
    
    # ===== 演示模型复用 =====
    print("\n" + "="*60)
    print("【演示】模型复用 - 加载保存的模型进行预测")
    print("="*60)
    
    # 重新加载模型（模拟实际使用场景）
    loaded_model = load_model(MODEL_PATH)
    
    # 获取一张测试图片
    test_images, test_labels = next(iter(test_loader))
    sample_image = test_images[0:1]  # 取第一张，(1, 1, 28, 28)
    sample_label = test_labels[0].item()
    
    # 使用加载的模型进行预测
    pred, probs = predict_single_image(loaded_model, sample_image)
    
    print(f"真实数字: {sample_label}")
    print(f"预测数字: {pred}")
    print(f"各数字概率: {probs.cpu().numpy()[0]}")
    print(f"置信度: {probs[0][pred].item()*100:.2f}%")


# ============================================================
# 第十部分：程序入口
# ============================================================

if __name__ == "__main__":
    # 运行完整流程
    # 参数说明:
    #   epochs: 训练轮数（3轮约1-2分钟，可根据需要调整）
    #   batch_size: 批次大小（128适合普通显卡，显卡显存小可改为64）
    run_pipeline()
