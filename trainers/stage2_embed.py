import torch
import torch.nn.functional as F
import logging
import os
import copy
from tqdm import tqdm


def train_host_model(host, encoder, train_loader, secret_wm, cfg, device):
    if hasattr(cfg, 'EMBED_MODE'):
        embed_mode = cfg.EMBED_MODE.lower()
    else:
        embed_mode = 'swem' if getattr(cfg, 'USE_SWEM', True) else 'uniform'

    stage_desc = f">>> Stage II: Embedding into Host ({cfg.DATASET}) [Mode: {embed_mode.upper()}] <<<"
    logging.info(stage_desc)

    for p in encoder.parameters(): p.requires_grad = False

    logging.info(f"Calculating fixed watermark targets using [{embed_mode.upper()}] strategy...")

    real_host = host.module if hasattr(host, 'module') else host

    initial_weights = [w.detach().clone() for w in real_host.get_target_layers()]
    target_patterns = []

    if embed_mode == 'fisher':
        logging.info("Computing Fisher Information (Gradients) for target layers...")
        host.train()
        optimizer = torch.optim.AdamW(host.parameters(), lr=cfg.STAGE2_LR)
        optimizer.zero_grad()

        imgs, labels = next(iter(train_loader))
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = host(imgs)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()

        grad_masks = []
        for w in real_host.get_target_layers():
            if w.grad is not None:
                g_abs = torch.abs(w.grad.detach().clone())
                g_mean = torch.mean(g_abs)
                g_mask = g_abs / (g_mean + 1e-6)
                g_mask = torch.clamp(g_mask, max=5.0)
            else:
                g_mask = torch.ones_like(w)
            grad_masks.append(g_mask)

        optimizer.zero_grad()

    with torch.no_grad():
        for i, w_orig in enumerate(initial_weights):
            lid_onehot = F.one_hot(torch.tensor([i]), cfg.VIT_NUM_LAYERS).float().to(device)
            wm_input = secret_wm.repeat(1, 1)
            target_pattern = encoder(wm_input, lid_onehot).squeeze()

            # ================= 🌟 核心消融掩码生成逻辑 =================
            if embed_mode == 'swem':
                mean_val = torch.mean(torch.abs(w_orig))
                mask_S = torch.abs(w_orig) / (mean_val + 1e-6)
                mask_S = torch.clamp(mask_S, max=5.0)

            elif embed_mode == 'uniform':
                # 均匀掩码：所有参数公平对待
                mask_S = torch.ones_like(w_orig)

            elif embed_mode == 'threshold':
                # 硬阈值掩码：仅保留绝对值最大的前 30%
                threshold_val = torch.quantile(torch.abs(w_orig).float(), 0.7)
                mask_S = (torch.abs(w_orig) >= threshold_val).float()

            elif embed_mode == 'fisher':
                # 梯度敏感掩码
                mask_S = grad_masks[i]

            else:
                raise ValueError(f"未知的嵌入模式: {embed_mode}")

            modulated_pattern = mask_S * target_pattern
            target_w = w_orig + cfg.WM_STRENGTH * modulated_pattern
            target_patterns.append(target_w)

            # 更新底层真实权重
            real_host.get_target_layers()[i].data.copy_(target_w)

    optimizer = torch.optim.AdamW(host.parameters(), lr=cfg.STAGE2_LR, weight_decay=1e-4)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=cfg.WARMUP_EPOCHS
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.STAGE2_EPOCHS - cfg.WARMUP_EPOCHS, eta_min=cfg.STAGE2_MIN_LR
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[cfg.WARMUP_EPOCHS]
    )

    host.train()
    best_acc = 0.0

    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(cfg.STAGE2_EPOCHS):
        loop = tqdm(train_loader, desc=f"Stage 2 [Epoch {epoch + 1}/{cfg.STAGE2_EPOCHS}]", leave=True)

        total_loss = 0
        correct = 0
        total = 0

        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = host(imgs)
                task_loss = F.cross_entropy(outputs, labels)

                reg_loss = 0
                targets = real_host.get_target_layers()

                # 正交子空间解耦约束
                embed_dim = 256
                for i, w_tensor in enumerate(targets):
                    # 只对包含水印特征的子流形区域施加严格的 L2 保真约束
                    w_sub = w_tensor[:embed_dim, :embed_dim]
                    target_sub = target_patterns[i][:embed_dim, :embed_dim]
                    reg_loss += F.mse_loss(w_sub, target_sub)

                loss = task_loss + cfg.LOSS_ALPHA * reg_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(host.parameters(), cfg.GRAD_CLIP)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            loop.set_postfix(Acc=f"{100. * correct / total:.2f}%", Loss=f"{loss.item():.4f}")

        scheduler.step()
        final_acc = 100. * correct / total
        current_lr = scheduler.get_last_lr()[0]

        logging.info(f"Epoch {epoch + 1} Summary: Acc={final_acc:.2f}%, AvgLoss={total_loss / len(train_loader):.4f}, LR={current_lr:.6f}")

        if final_acc > best_acc:
            best_acc = final_acc
            model_filename = f"best_{cfg.DATASET}_{embed_mode}.pth"
            save_path = os.path.join(cfg.MODEL_DIR, model_filename)
            torch.save(real_host.state_dict(), save_path)

            torch.save(encoder.state_dict(), os.path.join(cfg.MODEL_DIR, f"saved_encoder_{cfg.DATASET}_{embed_mode}.pth"))
            torch.save(secret_wm, os.path.join(cfg.MODEL_DIR, f"secret_wm_{cfg.DATASET}_{embed_mode}.pth"))
            loop.write(f"--> New Best Accuracy: {best_acc:.2f}% Saved to {model_filename}!")

    logging.info(f"Training Finished. Best Accuracy: {best_acc:.2f}%")