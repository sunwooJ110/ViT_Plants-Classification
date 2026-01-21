from dataclasses import dataclass
import torch


@dataclass
class Config:
    data_dir: str = "data"

    image_size: int = 224
    patch_size: int = 16
    in_chans: int = 3

    embed_dim: int = 256
    depth: int = 4          # 2 to 5
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    attn_dropout: float = 0.1

    batch_size: int = 32
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 0.05
    num_workers: int = 2

    seed: int = 42

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_path: str = "vit_plants_best.pt"
