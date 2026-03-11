"""
MNIST 手写数字识别器（tkinter 图形界面版）
============================================

【功能】
1. 弹出画板供用户手写数字
2. 点击"识别"按钮调用训练好的模型
3. 显示预测结果和置信度

【运行方式】
    python mnist_draw.py
"""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import PIL.ImageOps

# ==================== 配置 ====================
MODEL_PATH = Path("mnist_cnn_enhanced.pt")  # 使用增强版模型
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== 模型定义 ====================
class EnhancedCNN(nn.Module):
    """
    增强版卷积神经网络（与训练时相同）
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
            nn.MaxPool2d(2),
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
            nn.MaxPool2d(2),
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
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((3, 3)),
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
        return self.classifier(x)


# ==================== 模型加载 ====================
def load_model() -> EnhancedCNN:
    """加载训练好的模型"""
    model = EnhancedCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    print(f"模型已加载，设备: {DEVICE}")
    return model


# ==================== 图像预处理 ====================
def preprocess_from_pil(img: Image.Image, debug: bool = False) -> torch.Tensor:
    """
    从 PIL 图像（画板内容）转换为模型输入张量。
    不依赖屏幕坐标，只处理画板像素。
    """
    if debug:
        debug_dir = Path("debug")
        debug_dir.mkdir(exist_ok=True)
        img.save(debug_dir / "01_original.png")
    
    # 画板是黑底白字（背景=0, 数字=255）
    # MNIST 也是黑底白字，不需要反转
    # 但我们需要确保是灰度图像
    if img.mode != "L":
        img = img.convert("L")
    
    if debug:
        img.save(debug_dir / "02_gray.png")
    
    # 调整大小为 28×28
    img = img.resize((28, 28), Image.LANCZOS)
    
    if debug:
        img.save(debug_dir / "03_resized.png")
    
    # 画板是黑底白字，MNIST 也是黑底白字，不需要反转
    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0
    img_array = (img_array - 0.1307) / 0.3081
    
    if debug:
        debug_img = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
        debug_img = (debug_img * 255).astype(np.uint8)
        PIL.Image.fromarray(debug_img).save(debug_dir / "05_normalized.png")
    
    tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    return tensor.to(DEVICE)


# ==================== 预测函数 ====================
def predict(model: EnhancedCNN, image_tensor: torch.Tensor) -> tuple:
    """使用模型预测"""
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_digit = output.argmax(dim=1).item()
        confidence = probabilities[0][predicted_digit].item()
        probs_list = probabilities.cpu().numpy()[0].tolist()
    
    return predicted_digit, confidence, probs_list


# ==================== Tkinter 画板类 ====================
class DrawingCanvas:
    """手写画板"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("手写数字识别器")
        self.root.geometry("400x550")
        self.root.configure(bg='#f0f0f0')
        
        # 画板大小
        self.canvas_size = 280
        self.last_x = None
        self.last_y = None
        
        # 创建界面
        self.create_widgets()
        
    def create_widgets(self):
        """创建界面组件"""
        # 标题
        title_label = tk.Label(
            self.root, 
            text="请在下方画出数字 0-9",
            font=("微软雅黑", 16),
            bg='#f0f0f0'
        )
        title_label.pack(pady=10)
        
        # 画板（黑色背景，白色笔触）
        self.canvas = tk.Canvas(
            self.root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg='black',
            cursor='crosshair'
        )
        self.canvas.pack(pady=10)
        
        # 绑定鼠标事件
        self.canvas.bind('<B1-Motion>', self.draw)
        self.canvas.bind('<Button-1>', self.on_click)
        
        # 按钮框架
        btn_frame = tk.Frame(self.root, bg='#f0f0f0')
        btn_frame.pack(pady=10)
        
        # 识别按钮
        self.predict_btn = tk.Button(
            btn_frame,
            text="🔍 识别数字",
            font=("微软雅黑", 14),
            width=12,
            height=2,
            bg='#4CAF50',
            fg='white',
            command=self.on_predict
        )
        self.predict_btn.pack(side=tk.LEFT, padx=10)
        
        # 清除按钮
        self.clear_btn = tk.Button(
            btn_frame,
            text="🗑️ 清除",
            font=("微软雅黑", 14),
            width=8,
            height=2,
            bg='#f44336',
            fg='white',
            command=self.clear_canvas
        )
        self.clear_btn.pack(side=tk.LEFT, padx=10)
        
        # 结果显示区域
        result_frame = tk.Frame(self.root, bg='#f0f0f0')
        result_frame.pack(pady=10, fill=tk.BOTH, expand=True)
        
        # 预测结果
        self.result_label = tk.Label(
            result_frame,
            text="等待识别...",
            font=("微软雅黑", 32, "bold"),
            bg='#f0f0f0',
            fg='#333'
        )
        self.result_label.pack()
        
        # 置信度
        self.confidence_label = tk.Label(
            result_frame,
            text="",
            font=("微软雅黑", 14),
            bg='#f0f0f0',
            fg='#666'
        )
        self.confidence_label.pack(pady=5)
        
        # 概率条
        self.prob_frame = tk.Frame(result_frame, bg='#f0f0f0')
        self.prob_frame.pack(pady=10)
        
    def on_click(self, event):
        """鼠标按下"""
        self.last_x = event.x
        self.last_y = event.y
        
    def draw(self, event):
        """绘制线条"""
        if self.last_x is not None and self.last_y is not None:
            # 画白色线条（粗细8）
            self.canvas.create_line(
                self.last_x, self.last_y,
                event.x, event.y,
                fill='white',
                width=8,
                capstyle=tk.ROUND,
                smooth=True
            )
        self.last_x = event.x
        self.last_y = event.y
        
    def clear_canvas(self):
        """清除画板"""
        self.canvas.delete('all')
        # 强制刷新
        self.root.update_idletasks()
        self.root.update()
        
        self.result_label.config(text="等待识别...")
        self.confidence_label.config(text="")
        # 清空概率显示
        for widget in self.prob_frame.winfo_children():
            widget.destroy()
    
    def update_probability_display(self, probs):
        """更新概率分布显示"""
        # 清空旧显示
        for widget in self.prob_frame.winfo_children():
            widget.destroy()
        
        # 创建概率分布文本显示（更可靠）
        prob_text = "概率分布:\n"
        for i, p in enumerate(probs):
            bar = "█" * int(p * 20)  # 最多20个方块
            prob_text += f"  {i}: {p*100:5.1f}% {bar}\n"
        
        # 创建文本标签显示
        prob_label = tk.Label(
            self.prob_frame,
            text=prob_text,
            font=("Consolas", 9),
            bg='#f0f0f0',
            fg='#333',
            justify=tk.LEFT,
            anchor='w'
        )
        prob_label.pack()
        
    def get_canvas_as_pil(self) -> Image.Image:
        """
        直接从 Canvas 读取绘制内容，生成 280×280 的 PIL 图像（黑底白字）。
        不依赖屏幕截图，不受 DPI/坐标影响，保证只包含画板内容。
        """
        self.root.update_idletasks()
        self.root.update()
        
        img = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        draw = ImageDraw.Draw(img)
        
        for item_id in self.canvas.find_all():
            if self.canvas.type(item_id) != "line":
                continue
            coords = self.canvas.coords(item_id)
            if len(coords) < 4:
                continue
            try:
                width = int(float(self.canvas.itemcget(item_id, "width") or 8))
            except (ValueError, tk.TclError):
                width = 8
            width = max(1, min(width, 15))
            # 多段线：每相邻两点画一段
            for i in range(0, len(coords) - 2, 2):
                xy = [round(coords[i]), round(coords[i + 1]), round(coords[i + 2]), round(coords[i + 3])]
                draw.line(xy, fill=255, width=width)
        
        return img
        
    def on_predict(self):
        """识别按钮点击"""
        try:
            # 强制刷新窗口，确保画板内容是最新的
            self.canvas.update_idletasks()
            self.root.update_idletasks()
            self.root.update()
            
            # 直接从画板读取像素，不依赖屏幕坐标
            pil_img = self.get_canvas_as_pil()
            tensor = preprocess_from_pil(pil_img, debug=True)
            
            # 打印输入张量的统计信息，用于调试
            print(f"输入张量形状: {tensor.shape}")
            print(f"输入张量范围: [{tensor.min():.4f}, {tensor.max():.4f}]")
            print(f"输入张量均值: {tensor.mean():.4f}, 标准差: {tensor.std():.4f}")
            
            # 预测
            digit, confidence, probs = predict(model, tensor)
            
            # 显示结果
            self.result_label.config(text=f"预测: {digit}")
            self.confidence_label.config(text=f"置信度: {confidence*100:.1f}%")
            
            # 显示前3个概率
            top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]
            prob_text = "\n".join([f"数字 {i}: {p*100:.1f}%" for i, p in top3])
            
            # 更新概率显示
            self.update_probability_display(probs)
            
            print(f"预测: {digit}, 置信度: {confidence*100:.1f}%")
            print(f"概率分布: {[f'{p:.2f}' for p in probs]}")
            
        except Exception as e:
            print(f"识别错误: {e}")
            import traceback
            traceback.print_exc()
            self.result_label.config(text="识别失败")


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 加载模型
    print("正在加载模型...")
    model = load_model()
    
    # 创建 GUI
    root = tk.Tk()
    app = DrawingCanvas(root)
    root.mainloop()
