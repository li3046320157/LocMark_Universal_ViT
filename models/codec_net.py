import torch
import torch.nn as nn


class HolographicEncoder(nn.Module):
    def __init__(self, wm_len, num_layers, target_shape, embed_dim=256):
        super().__init__()
        self.target_shape = target_shape

        self.embed_dim = min(embed_dim, target_shape[0], target_shape[1])

        # 输入: 水印 + 层ID (OneHot)
        self.net = nn.Sequential(
            nn.Linear(wm_len + num_layers, 256),
            nn.LayerNorm(256),  # 稳压
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 512),
            nn.LayerNorm(512),  # 稳压
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, self.embed_dim * self.embed_dim),
            nn.Tanh()  # 限制扰动幅度在 [-1, 1] 之间
        )

        # 应用正交初始化，保证层索引的可分离性与高维正交性
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('leaky_relu', 0.2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, wm, layer_onehot):
        # 1. 生成微小的局部扰动
        x = torch.cat([wm, layer_onehot], dim=1)
        sub_perturbation = self.net(x).view(-1, 1, self.embed_dim, self.embed_dim)

        # 2. 创建与 ViT-Base 目标层一样大的全零矩阵
        batch_size = wm.size(0)
        device = wm.device
        full_perturbation = torch.zeros(batch_size, 1, *self.target_shape, device=device)

        # 3. 将局部扰动嵌入到权重矩阵的左上角
        full_perturbation[:, :, :self.embed_dim, :self.embed_dim] = sub_perturbation

        return full_perturbation


class HolographicDecoder(nn.Module):
    def __init__(self, wm_len, num_layers, target_shape, embed_dim=256):
        super().__init__()
        # 同样，解码器只聚焦于带有水印信号的局部切片
        self.embed_dim = min(embed_dim, target_shape[0], target_shape[1])
        input_dim = self.embed_dim * self.embed_dim

        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.LayerNorm(256),  # 解码端增加归一化，增强抗干扰能力
            nn.ReLU(inplace=True)
        )
        self.wm_head = nn.Linear(256, wm_len)
        self.loc_head = nn.Linear(256, num_layers)

    def forward(self, w):
        # 无视 ViT-Base 庞大的冗余权重，只裁剪含有水印的子流形区域
        w_sub = w[:, :, :self.embed_dim, :self.embed_dim]

        flat = w_sub.reshape(w.size(0), -1)
        feat = self.feature_extractor(flat)

        # 提取水印比特与层级定位概率
        return torch.sigmoid(self.wm_head(feat)), self.loc_head(feat)