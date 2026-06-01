import os

class Config:
    # ================= 基础设置 =================
    PROJECT_NAME = "LocMark_Universal_ViT"
    DEVICE = "cuda"
    SEED = 42

    # 支持的模式:
    # 'swem'      -> LocMark
    # 'uniform'   -> Baseline A (均匀嵌入，不考虑权重大小)
    # 'threshold' -> Baseline B (硬阈值，仅嵌入在前30%权重)
    # 'fisher'    -> Baseline C (基于 Fisher 梯度的敏感度嵌入)
    EMBED_MODE = 'fisher'

    # ================= 数据集设置 =================
    DATASET = 'cifar100'

    BATCH_SIZE = 128
    NUM_WORKERS = 8

    # ================= 模型架构 (ViT-Base) =================
    VIT_HIDDEN_DIM = 768
    VIT_NUM_LAYERS = 12
    VIT_NUM_HEADS = 12

    VIT_PATCH_SIZE = 16

    DROPOUT = 0.1

    # ================= 基础训练与水印参数 =================
    WM_LEN = 64
    LOSS_BETA = 1.0
    STAGE1_LR = 1e-3

    STAGE2_LR = 1e-4

    STAGE2_MIN_LR = 1e-6
    WARMUP_EPOCHS = 5
    GRAD_CLIP = 1.0

    # ================= 动态超参数分配 (保持您的神盾配置) =================
    if DATASET == 'mnist':
        WM_STRENGTH = 0.1
        LOSS_ALPHA = 100.0
        STAGE1_EPOCHS = 100
        STAGE2_EPOCHS = 20
    elif DATASET == 'cifar10':
        WM_STRENGTH = 0.05
        LOSS_ALPHA = 1.0
        STAGE1_EPOCHS = 100
        STAGE2_EPOCHS = 40
    elif DATASET == 'cifar100':
        WM_STRENGTH = 0.02
        LOSS_ALPHA = 1.0
        STAGE1_EPOCHS = 100
        STAGE2_EPOCHS = 50
    elif DATASET == 'cub200':
        WM_STRENGTH = 0.005
        LOSS_ALPHA = 1.0
        STAGE1_EPOCHS = 100
        STAGE2_EPOCHS = 50

        # ================= 攻击模拟 =================
    ATTACK_KEEP_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # ================= 路径 =================
    LOG_DIR = "./logs"
    DATA_DIR = "./data"
    MODEL_DIR = "./saved_models"

    @staticmethod
    def makedirs():
        os.makedirs(Config.LOG_DIR, exist_ok=True)
        os.makedirs(Config.DATA_DIR, exist_ok=True)
        os.makedirs(Config.MODEL_DIR, exist_ok=True)