import torch
import torch.nn as nn

class DetectionNeck(nn.Module):
    """
     Projects ViT feature map from 28x28 down to 7x7
    using strided convolutions, matching YOLOv1's grid.

    Input:  (B, embed_dim, 28, 28)
    Output: (B, 1024, 7, 7)
    """
    def __init__(self, in_channels: int = 512):
        super().__init__()
        self.neck = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(in_channels, 512, 3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),

            # 14x14 -> 7x7
            nn.Conv2d(512, 1024, 3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, 2),

            # Refine at 7x7
            nn.Conv2d(1024, 1024, 3, stride=1, padding=1),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.neck(x)