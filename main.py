import os
# 🚨 必须放在所有 import 的最前面，强制走国内镜像源下载预训练权重
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import logging
import pandas as pd
import random
import numpy as np
import torch.nn.functional as F
from utils.visualization import Visualizer
from config import Config
from utils.data_factory import get_data_loader
from models.vit_host import UniversalViT
from models.codec_net import HolographicEncoder, HolographicDecoder
from trainers.stage1_pretrain import train_codec
from trainers.stage2_embed import train_host_model
from utils.wofa_distortion import WOFADistortion

Config.makedirs()
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(message)s',
                    handlers=[
                        logging.FileHandler(f"{Config.LOG_DIR}/exp.log"),
                        logging.StreamHandler() # 让终端也能干净地看到日志
                    ])

if hasattr(Config, 'EMBED_MODE'):
    EMBED_MODE = Config.EMBED_MODE.lower()
else:
    EMBED_MODE = 'swem' if getattr(Config, 'USE_SWEM', True) else 'uniform'

SUFFIX = f"_{EMBED_MODE}"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def verify_experiment(host, decoder, secret_wm, cfg, device):
    print("\n" + "=" * 50)
    print(f">>> Starting Verification (Theft Simulation) [Mode: {EMBED_MODE.upper()}] <<<")
    print("=" * 50)

    distortion = WOFADistortion(device)


    real_host = host.module if hasattr(host, 'module') else host
    target_layers = real_host.get_target_layers()

    results = []
    best_path = os.path.join(cfg.MODEL_DIR, f"best_{cfg.DATASET}{SUFFIX}.pth")

    if os.path.exists(best_path):

        state_dict = torch.load(best_path, map_location=device)

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v

        real_host.load_state_dict(new_state_dict)
        print(f"Loaded best checkpoint: {best_path}")
    else:
        print(f"⚠️ Warning: Best model not found at {best_path}. Using current model weights.")

    from tqdm import tqdm
    pbar = tqdm(cfg.ATTACK_KEEP_RATIOS, desc="Simulating Attacks")

    for ratio in pbar:
        for layer_id, w_tensor in enumerate(target_layers):
            w_sample = w_tensor.unsqueeze(0).unsqueeze(0)
            corrupted = distortion.adaptive_pruning(w_sample, keep_ratio=ratio)

            decoder.eval()
            with torch.no_grad():
                pred_wm, pred_loc = decoder(corrupted)

            bit_acc = ((pred_wm > 0.5).float() == secret_wm).float().mean().item() * 100
            pred_layer = torch.argmax(pred_loc, dim=1).item()
            loc_success = (pred_layer == layer_id)

            results.append({
                "Dataset": cfg.DATASET,
                "Keep_Ratio": ratio,
                "Layer_ID": layer_id,
                "Bit_Accuracy": bit_acc,
                "Loc_Success": loc_success,
                "Pred_Layer": pred_layer
            })

    df = pd.DataFrame(results)
    csv_name = f"{Config.LOG_DIR}/results_{cfg.DATASET}{SUFFIX}.csv"
    df.to_csv(csv_name, index=False)
    print(f"\nVerification Done! Data saved to {csv_name}")

def main():
    torch.backends.cudnn.benchmark = True
    cfg = Config()
    setup_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Dataset: {cfg.DATASET}")
    print(f"Ablation Mode: {EMBED_MODE.upper()}")

    train_loader, in_channels, num_classes = get_data_loader(cfg.DATASET, cfg.BATCH_SIZE)

    host_model = UniversalViT(
        dataset_name=Config.DATASET,
        num_layers=Config.VIT_NUM_LAYERS,
        hidden_dim=Config.VIT_HIDDEN_DIM,
        patch_size=Config.VIT_PATCH_SIZE
    ).to(device)

    if torch.cuda.device_count() > 1:
        print(f"🔥 检测到 {torch.cuda.device_count()} 张 GPU，已自动开启 DataParallel 并发加速！")
        host_model = torch.nn.DataParallel(host_model)
    # =========================================================================


    real_host = host_model.module if hasattr(host_model, 'module') else host_model

    target_shape = real_host.get_target_layers()[0].shape
    encoder = HolographicEncoder(cfg.WM_LEN, cfg.VIT_NUM_LAYERS, target_shape).to(device)
    decoder = HolographicDecoder(cfg.WM_LEN, cfg.VIT_NUM_LAYERS, target_shape).to(device)

    secret_wm = torch.randint(0, 2, (1, cfg.WM_LEN)).float().to(device)

    key_save_path = os.path.join(cfg.MODEL_DIR, f"secret_wm_{cfg.DATASET}{SUFFIX}.pth")
    torch.save(secret_wm, key_save_path)

    # Stage 1: 训练 Codec
    train_codec(encoder, decoder, cfg, device)

    decoder_save_path = os.path.join(cfg.MODEL_DIR, f"saved_decoder_{cfg.DATASET}{SUFFIX}.pth")
    torch.save(decoder.state_dict(), decoder_save_path)

    # Stage 2: 嵌入 Host
    train_host_model(host_model, encoder, train_loader, secret_wm, cfg, device)

    # 验证实验
    verify_experiment(host_model, decoder, secret_wm, cfg, device)

    print("\n>>> All stages complete! Run visualization.py to generate updated plots. <<<")

if __name__ == '__main__':
    main()