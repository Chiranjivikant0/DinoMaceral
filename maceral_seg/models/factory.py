"""Model factory. All models return logits at input resolution."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES


def build_model(name, pretrained=True):
    name = name.lower()
    if name == "unet":
        from models.unet import UNet
        return UNet(num_classes=NUM_CLASSES)
    if name == "u_maceralnet":
        from models.u_maceralnet import UMaceralNet
        return UMaceralNet(num_classes=NUM_CLASSES)
    if name == "deeplabv3p":
        try:
            import segmentation_models_pytorch as smp
        except ImportError as e:
            raise ImportError("pip install segmentation-models-pytorch") from e
        return smp.DeepLabV3Plus(
            encoder_name="resnet101",
            encoder_weights="imagenet" if pretrained else None,
            classes=NUM_CLASSES)
    if name == "segformer_b2":
        return SegFormerWrap(pretrained)
    if name == "dinov2_lora":
        from models.dinov2_seg import DinoV2Seg
        return DinoV2Seg(num_classes=NUM_CLASSES)
    if name in ("dinov2_frozen", "dinov2_full"):     # same architecture, r=0
        from models.dinov2_seg import DinoV2Seg
        return DinoV2Seg(num_classes=NUM_CLASSES, lora_r=0)
    raise ValueError(f"unknown model {name}")


class SegFormerWrap(nn.Module):
    """HuggingFace SegFormer-B2 (ADE fine-tuned weights), full-res logits."""

    def __init__(self, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b2-finetuned-ade-512-512",
                num_labels=NUM_CLASSES, ignore_mismatched_sizes=True)
        else:
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b2", num_labels=NUM_CLASSES)
            self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        logits = self.net(pixel_values=x).logits          # B,C,H/4,W/4
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
