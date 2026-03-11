"""一个最小可运行的程序化神经网络示例。"""

import torch
from torch import nn


class ProgramNetwork(nn.Module):
    """简单的三层全连接网络，用于演示程序化建模流程。"""

    def __init__(self, input_dim: int = 2, hidden_dim: int = 16, output_dim: int = 1):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_dataset() -> tuple[torch.Tensor, torch.Tensor]:
    """构造一个简单的 XOR 数据集。"""

    inputs = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    labels = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    return inputs, labels


def train(model: ProgramNetwork, epochs: int = 5_000, lr: float = 1e-2) -> None:
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    inputs, labels = build_dataset()

    for epoch in range(epochs):
        preds = model(inputs)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 1_000 == 0:
            print(f"epoch {epoch + 1}: loss={loss.item():.4f}")

    with torch.no_grad():
        outputs = model(inputs)
        print("\n预测结果：")
        for sample, pred in zip(inputs, outputs):
            print(f"{sample.tolist()} -> {pred.item():.3f}")


if __name__ == "__main__":
    net = ProgramNetwork()
    train(net)