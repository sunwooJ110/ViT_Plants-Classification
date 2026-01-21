import argparse
from typing import Dict, Any

import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


from config import Config
from datasets.plant_dataset import DataConfig, get_dataloaders
from models.vit import ViT
from utils.seed import set_seed
from utils.train_utils import train_one_epoch
from utils.eval_utils import evaluate


def save_checkpoint(path: str, model: torch.nn.Module, cfg: Config, classes, best_val_acc: float) -> None:
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "cfg": cfg.__dict__,
        "classes": classes,
        "best_val_acc": best_val_acc,
    }
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.depth is not None:
        cfg.depth = args.depth
    if args.embed_dim is not None:
        cfg.embed_dim = args.embed_dim
    if args.image_size is not None:
        cfg.image_size = args.image_size
    if args.epochs is not None:
        cfg.epochs = args.epochs

    set_seed(cfg.seed)

    device = torch.device(cfg.device)

    data_cfg = DataConfig(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    train_loader, val_loader, classes = get_dataloaders(data_cfg)
    num_classes = len(classes)

    model = ViT(
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        in_chans=cfg.in_chans,
        num_classes=num_classes,
        embed_dim=cfg.embed_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        dropout=cfg.dropout,
        attn_dropout=cfg.attn_dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_acc = 0.0

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, device)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            save_checkpoint(cfg.save_path, model, cfg, classes, best_val_acc)

        print(
            f"epoch {epoch:02d} "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}"
        )

    print(f"best val acc {best_val_acc:.4f}")
    print(f"saved to {cfg.save_path}")


if __name__ == "__main__":
    main()
