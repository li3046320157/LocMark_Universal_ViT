import torch


class WOFADistortion:
    def __init__(self, device):
        self.device = device

    def partial_masking(self, weights, keep_ratio):
        # 1. 随机非结构化剪枝 (Random Pruning)
        mask = torch.bernoulli(torch.full_like(weights, keep_ratio)).to(self.device)
        return weights * mask

    def adaptive_pruning(self, weights, keep_ratio):
        # 2. 适应性剪枝 (Magnitude-based Pruning)
        if keep_ratio >= 1.0:
            return weights
        if keep_ratio <= 0.0:
            return torch.zeros_like(weights)

        # 🚨 【核心修复】：按 Batch 独立计算阈值，防止 7500 万参数混合排序导致显存爆炸
        B = weights.size(0)
        w_flat = torch.abs(weights).view(B, -1)  # 保留 Batch 维度: (B, 3072*768)

        # 使用 quantile 直接计算丢弃比例 (1 - keep_ratio) 对应的分位数阈值
        # 结果维度恢复为 (B, 1, 1, 1) 以便利用广播机制进行掩码计算
        thresholds = torch.quantile(w_flat, 1.0 - keep_ratio, dim=1).view(B, 1, 1, 1)

        mask = (torch.abs(weights) >= thresholds).float()
        return weights * mask

    def quantization(self, weights, bits=8):
        # 3. 权重量化 (Weight Quantization - 模拟 INT8/INT4 截断)
        # 修复：防止除零错误，针对每个 Batch 计算独立的 scale
        B = weights.size(0)
        w_flat = torch.abs(weights).view(B, -1)
        max_vals = torch.max(w_flat, dim=1)[0].view(B, 1, 1, 1)

        scale = (2 ** (bits - 1) - 1) / (max_vals + 1e-6)
        quantized = torch.round(weights * scale) / scale
        return quantized

    def geometric_noise(self, weights, std=0.01):
        # 4. 模拟微调漂移 (Weight Noise)
        noise = torch.randn_like(weights).to(self.device) * std
        return weights + noise

    def forward(self, weights, stage='train'):
        if stage != 'train':
            return weights

        out = weights.clone()

        # ================== 【学术核心：魔鬼训练 (Adversarial Data Augmentation)】 ==================
        # 通过复合失真，迫使 Decoder 学会免疫物理层面的参数破坏

        # 1. 30% 概率加入几何噪声 (模拟 Fine-tuning 漂移)
        if torch.rand(1).item() > 0.7:
            out = self.geometric_noise(out, std=0.02)

        # 2. 50% 概率加入量化截断 (模拟模型压缩，如转为 INT8 部署)
        if torch.rand(1).item() > 0.5:
            out = self.quantization(out, bits=8)

        # 3. 施加极限破坏剪枝 (保留率极其残酷：10% ~ 90%)
        # 即最高抹除 90% 的权重！这将逼迫水印通过全息纠错机制分布在其余空间。
        random_keep = torch.rand(1).item() * 0.8 + 0.1

        # 抛硬币决定剪枝策略：覆盖无差别攻击 (Random) 与 智能攻击 (Magnitude-based)
        if torch.rand(1).item() > 0.5:
            out = self.adaptive_pruning(out, keep_ratio=random_keep)
        else:
            out = self.partial_masking(out, keep_ratio=random_keep)
        # ============================================================================================

        return out