import math

import pytest
import torch
import torch.nn as nn

from seaseg.models.build import build_model, count_parameters


def _build_model(num_classes: int = 3) -> nn.Module:
    """Build a DeepLabV3+ ResNet-50 without downloading pretrained weights"""

    return build_model(
        arch="deeplabv3plus",
        encoder="resnet50",
        num_classes=num_classes,
        encoder_weights=None,
    )


def test_output_shape():
    """Assert output preserves spatial dimensions and has the requested classes"""
    model = _build_model()
    model.eval()

    x = torch.randn(2, 3, 64, 128)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (2, 3, 64, 128)


def test_num_classes_respected():
    """Assert model output channels match num_classes"""
    model = _build_model(num_classes=5)
    model.eval()

    x = torch.randn(2, 3, 64, 128)

    with torch.no_grad():
        out = model(x)

    assert out.shape[1] == 5


def test_output_is_logits():
    """Assert model returns raw logits rather than probabilities"""
    model = _build_model()
    model.eval()

    x = torch.randn(2, 3, 64, 128)

    with torch.no_grad():
        out = model(x)

    # Softmax converts logits into probabilities
    probs = torch.softmax(out, dim=1)

    # Probabilities across classes must sum to 1
    torch.testing.assert_close(
        probs.sum(dim=1),
        torch.ones(2, 64, 128),
    )

    # Raw logits do not necessarily sum to 1
    assert not torch.allclose(
        out.sum(dim=1),
        torch.ones(2, 64, 128),
    )

    # Logits are not restricted to the interval [0, 1].
    assert torch.any((out < 0) | (out > 1))


def test_eval_deterministic():
    """Assert evaluation mode produces identical outputs for identical inputs"""
    model = _build_model()
    model.eval()

    x = torch.randn(2, 3, 64, 128)

    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)

    assert torch.equal(out1, out2)


def test_train_mode_batch_of_one_fails():
    """Assert BatchNorm in the ASPP pooling branch requires more than one value per channel"""
    model = _build_model()
    model.train()

    x = torch.randn(1, 3, 64, 128)

    with pytest.raises(
        ValueError,
        match="Expected more than 1 value per channel",
    ):
        model(x)


def test_unknown_arch_raises():
    """Assert unknown architectures raise ValueError"""
    with pytest.raises(ValueError, match="invalid_arch"):
        build_model(
            "invalid_arch",
            "resnet50",
            encoder_weights=None,
        )


def test_parameter_count():
    """Assert parameter count agrees with an independent calculation and is plausible"""
    model = _build_model()

    # Independent calculation (multiply the dimensions of each parameter tensor)
    expected = sum(math.prod(p.shape) for p in model.parameters())

    actual = count_parameters(model)

    assert actual == expected

    # DeepLabV3+ ResNet-50 should have roughly 20M–35M parameters
    assert 20_000_000 <= actual <= 35_000_000


def test_count_parameters_hand_example():
    """Assert a Linear(4, 3) layer has 12 weights and 3 biases (15)"""
    model = nn.Linear(4, 3)

    assert count_parameters(model) == 15
