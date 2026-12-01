import torch
import torch.nn as nn
import torch.nn.functional as F

class dscnn(nn.Module):
  def __init__(self, num_classes: int=3):
    super(dscnn, self).__init__()

    #INPUT: Spectogram image 1x32x32
    #OUTPUT: 64x16x16
    self.c1 = nn.Conv2d(1, 64, kernel_size=3, stride=2, padding=1, bias=False)
    self.bn1 = nn.BatchNorm2d(64)

    #INPUT: 64x16x16
    #OUTPUT: 128x8x8
    self.dw1 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, groups=64, bias=False)
    self.bn_dw1 = nn.BatchNorm2d(64)
    self.pw1 = nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False)
    self.bn_pw1 = nn.BatchNorm2d(128)

    #INPUT: 128x8x8
    #OUTPUT: 256x4x4
    self.dw2 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, groups=128, bias=False)
    self.bn_dw2 = nn.BatchNorm2d(128)
    self.pw2 = nn.Conv2d(128, 256, kernel_size=1, stride=1, padding=0, bias=False)
    self.bn_pw2 = nn.BatchNorm2d(256)

    #INPUT: 256x4x4
    #OUTPUT: 256x1x1
    self.avg_pooling = nn.AdaptiveAvgPool2d((1, 1))

    #INPUT: 256x1x1
    #OUTPUT: 3
    self.dropout = nn.Dropout(0.3)
    self.f1 = nn.Linear(256, num_classes)

  def forward(self, x):
    #First Convo
    x = F.relu(self.bn1(self.c1(x)))

    #First DS block
    x = F.relu(self.bn_dw1(self.dw1(x)))
    x = F.relu(self.bn_pw1(self.pw1(x)))

    #Second DS block
    x = F.relu(self.bn_dw2(self.dw2(x)))
    x = F.relu(self.bn_pw2(self.pw2(x)))

    #Global pooling and flattening
    x = self.avg_pooling(x)
    x = x.view(-1, 256)

    #Out
    x = self.dropout(x)
    x = self.f1(x)

    return x

if __name__ == "__main__":
  model = dscnn(num_classes=3)
  x_test = torch.randn(1, 1, 32, 32)
  out = model(x_test)
  totalParams = sum(p.numel() for p in model.parameters())
  print(f"Output shape: {out.shape}")
  print(f"Parametri totali: {totalParams}")
  print(f"Peso modello FP32: ~{(totalParams * 4) / 1024:.2f} KB")


