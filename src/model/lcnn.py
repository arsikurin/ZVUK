import torch
import torch.nn as nn


class MFM(nn.Module):
    def __init__(self, in_channels, out_channels, conv, kernel_size=1, stride=1, padding=0):
        super().__init__()

        self.out_channels = out_channels

        if conv:
            self.filter = nn.Conv2d(in_channels, out_channels * 2, kernel_size, stride, padding, bias=False)
        else:
            self.filter = nn.Linear(in_channels, out_channels * 2, bias=False)

    def forward(self, x):
        x = self.filter(x)
        a, b = torch.split(x, self.out_channels, dim=1)

        return torch.max(a, b)


class LCNN(nn.Module):
    def __init__(self, num_classes=2, dropout_p=0.75, freq_bins=863, time_bins=600):
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2, bias=False),
            MFM(64, 32, conv=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False),
            MFM(64, 32, conv=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 96, kernel_size=3, stride=1, padding=1, bias=False),
            MFM(96, 48, conv=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(48)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=1, stride=1, padding=0, bias=False),
            MFM(96, 48, conv=True),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 128, kernel_size=3, stride=1, padding=1, bias=False),
            MFM(128, 64, conv=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False),
            MFM(128, 64, conv=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            MFM(64, 32, conv=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False),
            MFM(64, 32, conv=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            MFM(64, 32, conv=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.fc = nn.Linear((freq_bins // 16) * (time_bins // 16) * 32, 160, bias=False)
        self.mfm_fc = MFM(160, 80, conv=False)
        self.bn_fc = nn.BatchNorm1d(80)
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(80, num_classes, bias=True)

    def forward(self, data_object, **batch):
        x = self.layer1(data_object)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.mfm_fc(x)
        x = self.bn_fc(x)
        x = self.dropout(x)
        output = self.classifier(x)

        return {"logits": output}
