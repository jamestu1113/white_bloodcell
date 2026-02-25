import torch.nn as nn
import torchvision

# 參考來源: https://github.com/pytorch/vision/issues/2200#issuecomment-629229991
class MyResNet(torchvision.models.resnet.ResNet):
    def __init__(self, block, layers, num_classes):
        super(MyResNet, self).__init__(block, layers, num_classes)
        self.drop1 = nn.Dropout(0.88)
        self.bn2 = nn.BatchNorm2d(2048)
        self.fc1 = nn.Linear(in_features=2048, out_features=num_classes)
        del self.fc
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        # layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        # fc
        x = self.avgpool(x)
        x = self.drop1(x)
        x = self.bn2(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        return x
