import math
import time
import random
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import DataLoader

from config import ESPDL_NETWORKS, NETWORKS, get_config
from models import RetinaFace
from layers import PriorBox, MultiBoxLoss

from utils.dataset import WiderFaceDetection
from utils.training import ModelEMA, build_b2_optimizer, build_batch_scheduler, restore_rng_state, rng_state
from utils.transform import Augmentation, normalize_image_size
from utils.validation import evaluate_ap50, validation_loader


def parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='Training Arguments for RetinaFace')
    parser.add_argument(
        '--train-data',
        type=str,
        default='./data/widerface/train',
        help='Path to the training dataset directory.'
    )
    parser.add_argument(
        '--val-data',
        help='Independent labeled validation directory (experiment B default: ./data/widerface/val).'
    )
    parser.add_argument(
        '--network',
        type=str,
        default='resnet34',
        choices=NETWORKS,
        help='Backbone network architecture to use'
    )
    parser.add_argument('--num-workers', default=8, type=int, help='Number of workers to use for data loading.')

    # Traning arguments
    parser.add_argument('--num-classes', type=int, default=2, help='Number of classes in the dataset.')
    parser.add_argument('--batch-size', default=32, type=int, help='Number of samples in each batch during training.')
    parser.add_argument('--print-freq', type=int, default=10, help='Print frequency during training.')
    parser.add_argument('--epochs', type=int, help='Override the number of epochs in the model config.')

    # Optimizer and scheduler arguments
    parser.add_argument('--learning-rate', type=float, help='Peak learning rate (B2: 0.01, legacy: 0.001).')
    parser.add_argument('--min-learning-rate', type=float, help='Floor for the linear schedule (default: 0.0001).')
    parser.add_argument('--lr-schedule', choices=('linear', 'multistep'), help='B2 defaults to linear per batch.')
    parser.add_argument(
        '--lr-warmup-epochs', '--warmup-epochs', type=int,
        help='Warmup epochs (B2 linear default: 5; other recipes: 0).'
    )
    parser.add_argument('--power', type=float, default=0.9, help='Power for learning rate policy.')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum factor in SGD optimizer.')
    parser.add_argument('--weight-decay', default=5e-4, type=float, help='Weight decay (L2 penalty) for the optimizer.')
    parser.add_argument('--gamma', default=0.1, type=float, help='Gamma update for SGD.')

    parser.add_argument(
        '--save-dir',
        default='./weights',
        type=str,
        help='Directory where trained model checkpoints will be saved.'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume model, optimizer and scheduler from the checkpoint in --save-dir.')
    parser.add_argument(
        '--init-weights',
        type=str,
        default=None,
        help='Warm-start model and EMA from a state_dict weight file with fresh optimizer and LR schedule.',
    )
    parser.add_argument(
        '--cls-loss',
        choices=('ce', 'qfl'),
        default='ce',
        help='Classification loss type (default: ce; B3-A uses qfl).',
    )
    parser.add_argument(
        '--qfl-beta',
        type=float,
        default=2.0,
        help='Focusing exponent beta for Quality Focal Loss (default: 2.0).',
    )
    parser.add_argument(
        '--no-hnm',
        action='store_true',
        help='Disable hard negative mining and train on all non-ignored background anchors (B3-B).',
    )
    parser.add_argument(
        '--bbox-loss',
        choices=('smooth_l1', 'diou'),
        default='smooth_l1',
        help='Bounding-box regression loss (B3-C uses diou).',
    )
    parser.add_argument(
        '--assigner',
        choices=('fixed', 'atss'),
        default='fixed',
        help='Anchor assignment method (B4 uses adaptive ATSS).',
    )
    parser.add_argument(
        '--atss-topk',
        type=int,
        default=9,
        help='Nearest anchor candidates per feature level for ATSS.',
    )

    parser.add_argument(
        '--stop-after-epoch', type=int,
        help='Save the checkpoint and stop after this epoch without shortening the LR schedule.',
    )
    return parser.parse_args(argv)


def random_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train_one_epoch(
    model,
    criterion,
    optimizer,
    data_loader,
    epoch,
    device,
    loc_weight,
    epochs,
    print_freq=10,
    scaler=None,
    batch_scheduler=None,
    ema=None,
    grad_clip=None,
) -> None:
    model.train()
    batch_loss = []
    updates, skipped, max_grad = 0, 0, 0.0
    for batch_idx, (images, targets) in enumerate(data_loader):
        start_time = time.time()
        lr = optimizer.param_groups[0]["lr"]
        images = images.to(device, non_blocking=True)
        targets = [target.to(device, non_blocking=True) for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=scaler is not None):
            outputs = model(images)
        # IoU、框编码和各项损失保留 FP32；小框不经 FP16 量化。
        loss_loc, loss_conf, loss_land = criterion(outputs, targets)
        loss = loc_weight * loss_loc + loss_conf + loss_land
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"Non-finite training loss at epoch {epoch + 1}, batch {batch_idx + 1}")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if grad_clip is not None:
            norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip, error_if_nonfinite=scaler is None,
            ))
        if scaler is not None:
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            applied = scaler.get_scale() >= old_scale
        else:
            optimizer.step()
            applied = True
        if applied:
            if grad_clip is not None:
                if not math.isfinite(norm):
                    raise ValueError(f"Non-finite gradient norm at epoch {epoch + 1}, batch {batch_idx + 1}")
                max_grad = max(max_grad, norm)
            updates += 1
            if ema is not None:
                ema.update(model)
        else:
            skipped += 1
        if batch_scheduler is not None:
            batch_scheduler.step()

        if (batch_idx + 1) % print_freq == 0:
            print(
                f"Epoch: {epoch + 1}/{epochs} | Batch: {batch_idx + 1}/{len(data_loader)} | "
                f"Loss Localization : {loss_loc.item():.4f} | Classification: {loss_conf.item():.4f} | "
                f"Landmarks: {loss_land.item():.4f} | "
                f"LR: {lr:.8f} | Time: {(time.time() - start_time):.4f} s"
            )
        batch_loss.append(loss_value)
    if not updates:
        raise ValueError(f"No optimizer updates in epoch {epoch + 1}")
    print(f"Average batch loss: {np.mean(batch_loss):.7f}")
    if grad_clip is not None:
        print(f"Optimizer updates: {updates}; AMP overflow skips: {skipped}; max unclipped grad norm: {max_grad:.5g}")


def build_lr_scheduler(optimizer, milestones, gamma, warmup_epochs):
    if not warmup_epochs:
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    def lr_factor(epoch):
        # Epoch 从零开始：第 1 轮取 1/N，第 N 轮达到完整学习率。
        warmup = min((epoch + 1) / warmup_epochs, 1.0)
        return warmup * gamma ** sum(epoch >= milestone for milestone in milestones)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def save_checkpoint(data, path):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(data, temp)
    temp.replace(path)


def main(params):
    random_seed()
    cfg = get_config(params.network)
    epochs = cfg['epochs'] if params.epochs is None else params.epochs
    end_epoch = epochs if params.stop_after_epoch is None else params.stop_after_epoch
    experiment_b = params.network in ESPDL_NETWORKS
    target_h, target_w = normalize_image_size(cfg['image_size'])
    input_format = cfg.get('input_format', 'bgr_mean')
    schedule = params.lr_schedule or ('linear' if experiment_b else 'multistep')
    warmup = params.lr_warmup_epochs
    if warmup is None:
        warmup = 5 if experiment_b and schedule == 'linear' else 0
    lr = params.learning_rate if params.learning_rate is not None else (1e-2 if experiment_b else 1e-3)
    min_lr = params.min_learning_rate if params.min_learning_rate is not None else 1e-4
    if not 1 <= end_epoch <= epochs or params.batch_size <= 0 or params.print_freq <= 0 or params.num_workers < 0:
        raise ValueError("Invalid epochs, stop-after-epoch, batch size, print frequency or worker count")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if schedule == 'linear' and (not 0 <= warmup < epochs or not 0 < min_lr <= lr):
        raise ValueError("Linear schedule requires 0 <= warmup < epochs and 0 < min LR <= peak LR")
    if schedule == 'multistep' and (params.min_learning_rate is not None or not 0 <= warmup <= min(cfg['milestones'])):
        raise ValueError("Multistep has no min LR and warmup must end before the first milestone")
    if params.init_weights and params.resume:
        raise ValueError("--init-weights and --resume cannot be used together")
    if not math.isfinite(params.qfl_beta) or params.qfl_beta < 0:
        raise ValueError("qfl-beta must be non-negative and finite")
    if params.atss_topk <= 0:
        raise ValueError("atss-topk must be a positive integer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(params.save_dir)
    checkpoint_path = save_dir / f'{params.network}_checkpoint.ckpt'
    last_path = save_dir / f'{params.network}_last.pth'
    best_path = save_dir / f'{params.network}_best.pth'
    final_path = save_dir / f'{params.network}_final.pth'
    if experiment_b and not params.resume and any(
        path.exists() for path in (checkpoint_path, last_path, best_path, final_path)
    ):
        raise FileExistsError(f"Training outputs already exist in {save_dir}; use --resume or a new --save-dir")

    val_root = params.val_data or ('./data/widerface/val' if experiment_b else None)
    val_loader = None
    if val_root is not None:
        if Path(val_root).resolve() == Path(params.train_data).resolve():
            raise ValueError("Validation and training must use different dataset directories")
        val_loader = validation_loader(val_root, (target_h, target_w), params.batch_size, params.num_workers,
                                       pin_memory=device.type == "cuda", input_format=input_format)

    dataset = WiderFaceDetection(
        params.train_data,
        Augmentation.from_config(cfg),
        skip_empty=True,
    )
    data_loader = DataLoader(
        dataset,
        batch_size=params.batch_size,
        shuffle=True,
        num_workers=params.num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if len(data_loader) == 0:
        raise ValueError(f"Training has only {len(dataset)} labeled images for batch size {params.batch_size}")
    print("Data successfully loaded!")

    priors = PriorBox(cfg, (target_h, target_w)).generate_anchors()
    if params.assigner == 'atss':
        atss_level_counts = [
            math.ceil(target_h / step) * math.ceil(target_w / step) * len(min_sizes)
            for step, min_sizes in zip(cfg['steps'], cfg['min_sizes'], strict=True)
        ]
    else:
        atss_level_counts = None
    criterion = MultiBoxLoss(
        priors, 0.35, 7, cfg['variance'], device=device,
        cls_loss=params.cls_loss, qfl_beta=params.qfl_beta, use_hnm=not params.no_hnm,
        bbox_loss=params.bbox_loss, assigner=params.assigner,
        atss_level_counts=atss_level_counts, atss_topk=params.atss_topk,
    )
    model = RetinaFace(
        cfg={**cfg, 'pretrain': cfg['pretrain'] and not params.resume and not params.init_weights}
    ).to(device)
    if params.init_weights:
        init_path = Path(params.init_weights)
        if not init_path.is_file():
            raise FileNotFoundError(f"Init weights not found: {init_path}")
        init_state = torch.load(init_path, map_location="cpu", weights_only=True)
        model.load_state_dict(init_state, strict=True)
        print(f"Warm-start weights loaded: {init_path}")
    scaler = torch.amp.GradScaler("cuda") if experiment_b and device.type == "cuda" else None
    ema = ModelEMA(model) if experiment_b else None
    optimizer = (build_b2_optimizer(model, lr, params.momentum, params.weight_decay) if experiment_b else
                 torch.optim.SGD(model.parameters(), lr=lr, momentum=params.momentum, weight_decay=params.weight_decay))
    if schedule == 'linear':
        lr_scheduler = build_batch_scheduler(optimizer, min_lr, len(data_loader), epochs, warmup)
    else:
        lr_scheduler = build_lr_scheduler(optimizer, cfg['milestones'], params.gamma, warmup)
    legacy_options = (lr, params.gamma, warmup, tuple(cfg['milestones']))
    schedule_options = legacy_options if not experiment_b and schedule == 'multistep' else {
        'recipe': 'b2' if experiment_b else 'linear',
        'lr': lr, 'min_lr': min_lr, 'warmup': warmup, 'schedule': schedule,
        'multistep': legacy_options if schedule == 'multistep' else None,
        'steps_per_epoch': len(data_loader), 'epochs': epochs, 'batch_size': params.batch_size,
        'num_workers': params.num_workers, 'momentum': params.momentum, 'weight_decay': params.weight_decay,
        'amp': scaler is not None, 'train_data': str(Path(params.train_data).resolve()),
        'val_data': str(Path(val_root).resolve()) if val_root else None,
    }
    if isinstance(schedule_options, dict) and (params.cls_loss != 'ce' or params.no_hnm):
        schedule_options['cls_loss'] = params.cls_loss
        schedule_options['qfl_beta'] = float(params.qfl_beta)
        if params.no_hnm:
            schedule_options['use_hnm'] = False
        if params.bbox_loss != 'smooth_l1':
            schedule_options['bbox_loss'] = params.bbox_loss
        if params.assigner != 'fixed':
            schedule_options['assigner'] = params.assigner
            schedule_options['atss_topk'] = params.atss_topk

    start_epoch = 0
    best_ap50 = None
    if params.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        saved_schedule = checkpoint.get("schedule_options")
        if saved_schedule is None and not experiment_b and schedule == 'multistep' and not warmup:
            saved_schedule = schedule_options
        if saved_schedule != schedule_options:
            raise ValueError("Incompatible checkpoint: use the same recipe, schedule, dataset and batch settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        if ema is not None:
            ema.load_state_dict(checkpoint["ema"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        if "rng" in checkpoint:
            restore_rng_state(checkpoint["rng"])
        start_epoch = checkpoint["epoch"] + 1
        best_ap50 = checkpoint.get("best_ap50")
        if best_ap50 is not None and val_loader is None:
            raise ValueError("Resume with the same independent validation split")
        if best_ap50 is not None and not best_path.is_file():
            raise FileNotFoundError(f"Missing best weights from this run: {best_path}")
        print(f"Resuming from {checkpoint_path} at epoch {start_epoch + 1}")

    if start_epoch >= end_epoch:
        raise ValueError(f"Checkpoint already reached {start_epoch} epochs (requested stop: {end_epoch})")
    save_dir.mkdir(parents=True, exist_ok=True)
    if experiment_b:
        cls_desc = f"QFL(beta={params.qfl_beta:g})" if params.cls_loss == 'qfl' else "CE"
        hnm_desc = "no-HNM" if params.no_hnm else "HNM 7:1"
        assign_desc = f"ATSS topk={params.atss_topk}" if params.assigner == 'atss' else "fixed IoU"
        print(f"B2[{params.network} {target_w}x{target_h} {input_format}]: SGD Nesterov | {cls_desc} | {hnm_desc} | bbox={params.bbox_loss} | assign={assign_desc} | {schedule} | LR {lr:g} / {min_lr:g} | warmup {warmup} | "
              f"EMA on | clip 10 | AMP {scaler is not None} | {len(data_loader)} batches/epoch")
    print("Training started!")
    selected_model = ema.model if ema is not None else model
    for epoch in range(start_epoch, end_epoch):
        train_one_epoch(
            model, criterion, optimizer, data_loader, epoch, device,
            cfg['loc_weight'], epochs, params.print_freq, scaler=scaler,
            batch_scheduler=lr_scheduler if schedule == 'linear' else None,
            ema=ema, grad_clip=10.0 if experiment_b else None,
        )
        state = selected_model.state_dict()
        if val_loader is not None:
            ap50 = evaluate_ap50(selected_model, val_loader, cfg, device)
            print(f"Independent validation AP50: {ap50:.4%}")
            if best_ap50 is None or ap50 > best_ap50:
                best_ap50 = ap50
                save_checkpoint(state, best_path)
                print(f"Best weights saved: {best_path}")

        if schedule == 'multistep':
            lr_scheduler.step()
        save_checkpoint({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "schedule_options": schedule_options,
            "epoch": epoch,
            "best_ap50": best_ap50,
            "ema": ema.state_dict() if ema is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng": rng_state(device.type == "cuda"),
        }, checkpoint_path)
        save_checkpoint(state, last_path)

    if end_epoch == epochs:
        save_checkpoint(selected_model.state_dict(), final_path)
    else:
        print(f"Stopped after epoch {end_epoch}/{epochs}; checkpoint is ready for --resume.")

if __name__ == '__main__':
    main(parse_args())
