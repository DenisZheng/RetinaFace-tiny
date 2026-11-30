import math
import time
import random
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import DataLoader

from config import MOBILENET_V2_035, NETWORKS, get_config
from models import RetinaFace
from layers import PriorBox, MultiBoxLoss

from utils.dataset import WiderFaceDetection
from utils.transform import Augmentation, BGR_MEAN
from utils.validation import evaluate_ap50, validation_loader


def parse_args():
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
    parser.add_argument('--learning-rate', default=1e-3, type=float, help='Initial learning rate.')
    parser.add_argument(
        '--lr-warmup-epochs', '--warmup-epochs', type=int, default=0,
        help='Number of linear warmup epochs (0 keeps the baseline learning rate schedule).'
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

    args = parser.parse_args()

    return args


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
    scaler=None
) -> None:
    model.train()
    batch_loss = []
    for batch_idx, (images, targets) in enumerate(data_loader):
        start_time = time.time()
        images = images.to(device)
        targets = [target.to(device) for target in targets]

        with torch.amp.autocast("cuda", enabled=scaler is not None):
            outputs = model(images)
            loss_loc, loss_conf, loss_land = criterion(outputs, targets)
            loss = loc_weight * loss_loc + loss_conf + loss_land
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError(f"Non-finite training loss at epoch {epoch + 1}, batch {batch_idx + 1}")

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Print training status
        if (batch_idx + 1) % print_freq == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch: {epoch + 1}/{epochs} | Batch: {batch_idx + 1}/{len(data_loader)} | "
                f"Loss Localization : {loss_loc.item():.4f} | Classification: {loss_conf.item():.4f} | "
                f"Landmarks: {loss_land.item():.4f} | "
                f"LR: {lr:.8f} | Time: {(time.time() - start_time):.4f} s"
            )
        batch_loss.append(loss_value)
    print(f"Average batch loss: {np.mean(batch_loss):.7f}")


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
    warmup = params.lr_warmup_epochs
    if epochs <= 0 or params.batch_size <= 0 or params.print_freq <= 0 or params.num_workers < 0:
        raise ValueError("Epochs, batch size and print frequency must be positive; workers must be non-negative")
    if not 0 <= warmup <= min(cfg['milestones']):
        raise ValueError("Warmup must be non-negative and end before the first learning-rate milestone")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experiment_b = params.network == MOBILENET_V2_035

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
        val_loader = validation_loader(val_root, cfg['image_size'], params.batch_size, params.num_workers,
                                       pin_memory=device.type == "cuda")

    dataset = WiderFaceDetection(
        params.train_data,
        Augmentation(cfg['image_size'], BGR_MEAN, scale_min_face_size=cfg.get('scale_min_face_size', False)),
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

    # 构造与实际训练尺寸完全一致的 Anchor，不改原来的损失或匹配逻辑。
    priors = PriorBox(cfg, (cfg['image_size'], cfg['image_size'])).generate_anchors().to(device)
    criterion = MultiBoxLoss(priors=priors, threshold=0.35, neg_pos_ratio=7, variance=cfg['variance'], device=device)
    model = RetinaFace(cfg={**cfg, 'pretrain': cfg['pretrain'] and not params.resume}).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=params.learning_rate,
        momentum=params.momentum,
        weight_decay=params.weight_decay,
    )
    schedule_options = (params.learning_rate, params.gamma, warmup, tuple(cfg['milestones']))
    lr_scheduler = build_lr_scheduler(optimizer, cfg['milestones'], params.gamma, warmup)

    start_epoch = 0
    best_ap50 = None
    if params.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        saved_schedule = checkpoint.get("schedule_options")
        if saved_schedule is None:
            if experiment_b or warmup:
                raise ValueError("Checkpoint has no compatible learning-rate schedule")
        elif saved_schedule != schedule_options:
            raise ValueError("Resume with the same learning-rate, gamma and warmup settings as the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_ap50 = checkpoint.get("best_ap50")
        if best_ap50 is not None and val_loader is None:
            raise ValueError("Resume with the same independent validation split")
        if best_ap50 is not None and not best_path.is_file():
            raise FileNotFoundError(f"Missing best weights from this run: {best_path}")
        print(f"Resuming from {checkpoint_path} at epoch {start_epoch + 1}")

    if start_epoch >= epochs:
        raise ValueError(f"Checkpoint already reached {start_epoch} epochs (requested {epochs})")
    save_dir.mkdir(parents=True, exist_ok=True)
    print("Training started!")
    for epoch in range(start_epoch, epochs):
        train_one_epoch(
            model, criterion, optimizer, data_loader, epoch, device,
            cfg['loc_weight'], epochs, params.print_freq,
        )
        state = model.state_dict()
        if val_loader is not None:
            ap50 = evaluate_ap50(model, val_loader, cfg, device)
            print(f"Independent validation AP50: {ap50:.4%}")
            if best_ap50 is None or ap50 > best_ap50:
                best_ap50 = ap50
                save_checkpoint(state, best_path)
                print(f"Best weights saved: {best_path}")

        # 保存下一轮将使用的学习率；恢复后不重复上一轮的调度。
        lr_scheduler.step()
        save_checkpoint({
            "model": state,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "schedule_options": schedule_options,
            "epoch": epoch,
            "best_ap50": best_ap50,
        }, checkpoint_path)
        save_checkpoint(state, last_path)

    save_checkpoint(model.state_dict(), final_path)

if __name__ == '__main__':
    main(parse_args())
