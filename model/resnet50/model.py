import torch
import torch.nn as nn

class MockResNet50(nn.Module):

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        # Định nghĩa các lớp cơ bản của ResNet để giả lập cấu trúc
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Thân mô hình thu gọn giúp weights siêu nhẹ
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

def get_resnet50_model(num_classes: int = 1000) -> MockResNet50:
    """Khởi tạo và trả về mô hình MockResNet50."""
    return MockResNet50(num_classes=num_classes)
