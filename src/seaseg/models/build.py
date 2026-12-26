import segmentation_models_pytorch as smp
import torch.nn as nn


def build_model(
    arch: str, encoder: str, num_classes: int = 3, encoder_weights: str | None = "imagenet"
) -> nn.Module:
    """Builds smp model for the given arch
    Raises ValueError on an unknown arch
    In: arch, e.g. "deeplabv3plus";
        encoder, e.g. "resnet50";
        num_classes, default 3 (0, 1, 2);
        encoder_weights, default come from "imagenet"
    Out: model, maps (B, 3, H, W) float32 to (B, num_classes, H, W) logits
    """

    # Valid arches (update as more are added)
    valid_arches = {"deeplabv3plus"}

    if arch not in valid_arches:
        raise ValueError(f"Unknown arch '{arch}'; expected one of {valid_arches}")

    # Create model (in_channels set to 3 for RGB)
    model = smp.DeepLabV3Plus(
        encoder_name=encoder, encoder_weights=encoder_weights, in_channels=3, classes=num_classes
    )
    return model


def count_parameters(model: nn.Module) -> int:
    """Sums the element counts of all parameters
    In: model, from build_model
    Out: sum_param_el, sum of parameter elements
    """

    # Iterate over parameters and sum element counts
    sum_param_el = sum(p.numel() for p in model.parameters())

    return sum_param_el
