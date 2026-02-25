from ResNet_TripletLoss.ResNet import ResNet18
import torch.nn as nn
import torch


class ResNet18Triplet(nn.Module):
    def __init__(self, num_classes=10, embedding_dim=128):
        super(ResNet18Triplet, self).__init__()
        self.backbone = ResNet18()
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embedding_dim)  # 修改最后一层输出 embedding
        self.classifier = nn.Linear(embedding_dim, num_classes)  # 添加分类头
    def _forward_impl(self, x):
        # 从 ResNet 类复制 _forward_impl 方法，去掉最后一层全连接层
        # See note [TorchScript super()]
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        #x = self.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    def forward(self, x):
        x = self._forward_impl(x)
        embedding = self.backbone.fc(x)
        logits = self.classifier(embedding)
        return embedding, logits
