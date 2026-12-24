"""Default torchvision transforms for SFEW 2.0 frames.

Every image in the corpus is a 143x181 portrait PNG with the face roughly
filling the frame, so no face detection or cropping is applied here.
"""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(
    size: int = 224,
    hflip: bool = True,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    scale: tuple[float, float] = (0.85, 1.0),
) -> transforms.Compose:
    """Augmentation for the train split.

    ``ratio`` is limited to the portrait range of the source frames so crops do
    not sample landscape windows that the corpus never contains.
    """
    operations: list = [
        transforms.RandomResizedCrop(size, scale=scale, ratio=(0.75, 1.0)),
    ]
    if hflip:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(operations)


def eval_transform(
    size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic resize for val/test.

    The 143x181 frames are squashed to a square, which is the convention used by
    most SFEW 2.0 baselines; pass ``size=0`` to keep the native resolution.
    """
    operations: list = []
    if size:
        operations.append(transforms.Resize((size, size)))
    operations += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(operations)
