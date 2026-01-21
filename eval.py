import argparse
import torch

from config import Config
from datasets.plant_dataset import DataConfig, get_test_loader
from models.vit import ViT
from utils.eval_utils import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir

    device = torch.device(cfg.device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    classes = ckpt["classes"]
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

    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    data_cfg = DataConfig(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    test_loader = get_test_loader(data_cfg)

    te_loss, te_acc = evaluate(model, test_loader, device)
    print(f"test loss {te_loss:.4f} acc {te_acc:.4f}")


if __name__ == "__main__":
    main()
