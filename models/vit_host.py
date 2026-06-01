import torch
import torch.nn as nn
import timm
from config import Config


class UniversalViT(nn.Module):
    def __init__(self, dataset_name=None, num_layers=None, hidden_dim=None, patch_size=None):

        super().__init__()

        if dataset_name is None:
            dataset_name = Config.DATASET

        dataset_name = dataset_name.lower()
        if dataset_name == 'mnist':
            in_channels, num_classes = 1, 10
        elif dataset_name == 'cifar10':
            in_channels, num_classes = 3, 10
        elif dataset_name == 'cifar100':
            in_channels, num_classes = 3, 100
        elif dataset_name == 'cub200':
            in_channels, num_classes = 3, 200
        else:
            raise ValueError(f"不支持的数据集格式: {dataset_name}")

        print(f"[*] 正在加载标准 ViT-Base 模型 (预训练权重), 数据集: {dataset_name}")

        self.model = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            in_chans=in_channels,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)

    def get_target_layers(self):
        """
        获取水印嵌入的目标层。
        在 timm 的 ViT 源码中，Transformer 块被命名为 blocks。
        每个 block 里的 MLP 第一层被命名为 mlp.fc1
        我们提取所有 12 个层的 fc1 权重，完美对接您的 SWEM 水印机制！
        """
        return [block.mlp.fc1.weight for block in self.model.blocks]