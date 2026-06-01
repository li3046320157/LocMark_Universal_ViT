import torch
import torch.nn.functional as F
from utils.wofa_distortion import WOFADistortion
import logging
from tqdm import tqdm


def train_codec(encoder, decoder, cfg, device):
    # ================== 【消融实验多态开关】 ==================
    if hasattr(cfg, 'EMBED_MODE'):
        embed_mode = cfg.EMBED_MODE.lower()
    else:
        use_swem = getattr(cfg, 'USE_SWEM', True)
        embed_mode = 'swem' if use_swem else 'uniform'
    # ==========================================================

    logging.info(f">>> Stage I: Pre-training Watermark Codec (Domain Alignment) | Mode: {embed_mode.upper()} <<<")
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=cfg.STAGE1_LR)
    distortion = WOFADistortion(device)

    progress_bar = tqdm(range(cfg.STAGE1_EPOCHS), desc="Stage 1 Training", unit="epoch")

    std_dev = 0.05

    for epoch in progress_bar:
        total_loss = 0
        total_wm_loss = 0

        for _ in range(100):
            wm = torch.randint(0, 2, (cfg.BATCH_SIZE, cfg.WM_LEN)).float().to(device)
            lid = torch.randint(0, cfg.VIT_NUM_LAYERS, (cfg.BATCH_SIZE,)).to(device)
            lid_onehot = F.one_hot(lid, cfg.VIT_NUM_LAYERS).float()

            pattern = encoder(wm, lid_onehot)
            simulated_W = torch.randn_like(pattern) * std_dev

            # ================== 核心修改：模拟四种掩码分布 ==================
            if embed_mode == 'swem':
                mean_val = torch.mean(torch.abs(simulated_W))
                mask_S = torch.clamp(torch.abs(simulated_W) / (mean_val + 1e-6), max=5.0)

            elif embed_mode == 'uniform':
                mask_S = torch.ones_like(simulated_W)

            elif embed_mode == 'threshold':
                B = simulated_W.size(0)
                w_flat = torch.abs(simulated_W).view(B, -1)
                threshold_val = torch.quantile(w_flat, 0.7, dim=1).view(B, 1, 1, 1)
                mask_S = (torch.abs(simulated_W) >= threshold_val).float()

            elif embed_mode == 'fisher':
                simulated_grad = torch.abs(torch.randn_like(simulated_W))
                mask_S = torch.clamp(simulated_grad / (torch.mean(simulated_grad) + 1e-6), max=5.0)

            else:
                mask_S = torch.ones_like(simulated_W)

            embedded_pattern = simulated_W + cfg.WM_STRENGTH * mask_S * pattern
            distorted = distortion.forward(embedded_pattern, stage='train')
            pred_wm, pred_loc = decoder(distorted)

            loss_wm = F.binary_cross_entropy(pred_wm, wm)
            loss_loc = F.cross_entropy(pred_loc, lid)
            loss = loss_wm + loss_loc

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            total_wm_loss += loss_wm.item()

        progress_bar.set_postfix({
            "Loss": f"{total_loss / 100:.4f}",
            "WM_Loss": f"{total_wm_loss / 100:.4f}"
        })