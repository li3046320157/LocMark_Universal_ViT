import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import Config
from models.vit_host import UniversalViT
from models.codec_net import HolographicDecoder
from utils.data_factory import get_data_loader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def adaptive_pruning(weights, keep_ratio):
    if keep_ratio >= 1.0: return weights
    if keep_ratio <= 0.0: return torch.zeros_like(weights)
    B = weights.size(0)
    w_flat = torch.abs(weights).view(B, -1)
    thresholds = torch.quantile(w_flat, 1.0 - keep_ratio, dim=1).view(B, 1, 1, 1)
    mask = (torch.abs(weights) >= thresholds).float()
    return weights * mask


def run_comprehensive_ablation():
    cfg = Config()
    ds = cfg.DATASET
    modes = ['swem', 'fisher', 'threshold', 'uniform']
    keep_ratios = [0.9, 0.7, 0.5, 0.3, 0.1]

    print("\n" + "=" * 115)
    print(f"🔬 5.7节 终极消融实验: 主任务保真度、提取率与定位率全面评估 ({ds.upper()})")
    print("=" * 115)

    # 获取纯净测试集用于评估主任务准确率
    print("[*] 正在准备测试集 (用于评估未剪枝时的初始主任务保真度)...")
    test_loader, _, _ = get_data_loader(ds, batch_size=128, is_train=False)

    header = f"| {'嵌入机制 (Method)':<20} | {'主任务保真度 (Acc)':<15} | " + " | ".join(
        [f"R={r:.1f} (提/定)" for r in keep_ratios]) + " |"
    print(header)
    print("|" + "-" * 22 + "|" + "-" * 18 + "|" + "|".join(["-" * 15 for _ in keep_ratios]) + "|")

    name_map = {
        'swem': 'LocMark (Ours)',
        'fisher': 'Fisher-Saliency',
        'threshold': 'High-Magnitude',
        'uniform': 'Uniform Baseline'
    }

    for mode in modes:
        model_path = os.path.join(cfg.MODEL_DIR, f'best_{ds}_{mode}.pth')
        decoder_path = os.path.join(cfg.MODEL_DIR, f'saved_decoder_{ds}_{mode}.pth')
        wm_path = os.path.join(cfg.MODEL_DIR, f'secret_wm_{ds}_{mode}.pth')

        if not os.path.exists(model_path):
            continue

        # 1. 加载宿主模型
        model = UniversalViT(dataset_name=ds, patch_size=16).to(DEVICE)
        state_dict = torch.load(model_path, map_location=DEVICE)
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        model.eval()

        # 2. 测算当前变体的主任务准确率 (Main Task Accuracy)
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        main_task_acc = (correct / total) * 100

        # 3. 加载解码器与秘钥
        target_shape = model.get_target_layers()[0].shape
        decoder = HolographicDecoder(cfg.WM_LEN, cfg.VIT_NUM_LAYERS, target_shape).to(DEVICE)
        decoder.load_state_dict(torch.load(decoder_path, map_location=DEVICE))
        decoder.eval()
        injected_wms = torch.load(wm_path, map_location=DEVICE).to(DEVICE)

        # 4. 极限剪枝下的提取率与定位率评估
        row_results = []
        for kr in keep_ratios:
            bit_accs, loc_accs = [], []
            with torch.no_grad():
                for layer_id, w_tensor in enumerate(model.get_target_layers()):
                    w_sample = w_tensor.unsqueeze(0).unsqueeze(0)
                    w_pruned = adaptive_pruning(w_sample, keep_ratio=kr)
                    pred_wm, pred_loc = decoder(w_pruned)

                    # 提取率
                    acc = ((pred_wm > 0.5).float() == injected_wms).float().mean().item() * 100
                    bit_accs.append(acc)

                    # 定位率
                    pred_layer = torch.argmax(pred_loc, dim=1).item()
                    loc_accs.append(100.0 if pred_layer == layer_id else 0.0)

            avg_bit = np.mean(bit_accs)
            avg_loc = np.mean(loc_accs)
            row_results.append(f"{avg_bit:>5.1f}%/{avg_loc:>5.1f}%")

        res_str = " | ".join([f"{res:>13}" for res in row_results])
        print(f"| **{name_map[mode]:<18}** | {main_task_acc:>11.2f}%    | {res_str} |")

    print("=" * 115)

if __name__ == '__main__':
    run_comprehensive_ablation()