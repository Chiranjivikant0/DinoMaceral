"""Experiment configuration for coal maceral segmentation benchmark."""
from dataclasses import dataclass, field


CLASSES = ["vitrinite", "inertinite", "liptinite"]
NUM_CLASSES = 3
IGNORE_INDEX = 255
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@dataclass
class Config:
    # data
    root: str = "."                # folder containing prepared/{images,masks,splits.csv,metadata.csv}
    crop: int = 512
    scale_min: float = 0.75
    scale_max: float = 1.5
    # model
    model: str = "unet"            # unet | u_maceralnet | deeplabv3p | segformer_b2
    pretrained: bool = True        # for deeplabv3p / segformer_b2 encoders
    # training
    epochs: int = 80
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 0
    num_workers: int = 2
    # loss
    w_ce: float = 1.0
    w_focal: float = 1.0
    w_dice: float = 1.0
    focal_gamma: float = 2.0
    use_class_weights: bool = True
    class_weight_power: float = 0.5   # inverse-frequency ^ power
    # eval
    tile: int = 512
    tile_stride: int = 384
    val_every: int = 2
    boundary_tol: int = 2
    # io
    out: str = "runs/exp"
    resume: str = ""


# Per-model defaults applied on top of Config in train.py
MODEL_DEFAULTS = {
    "unet":         dict(epochs=100, lr=1e-3,  batch_size=8),
    "u_maceralnet": dict(epochs=100, lr=1e-3,  batch_size=6),
    "deeplabv3p":   dict(epochs=60,  lr=6e-4,  batch_size=8),
    "segformer_b2": dict(epochs=60,  lr=6e-5,  batch_size=8, weight_decay=1e-2),
}
