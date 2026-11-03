"""
Data augmentation, shared by all models.

Training: RandomResizedCrop (scale 0.2-1.0, bicubic), horizontal flip (p=0.5), RandAugment
(n=2, m=9), ImageNet normalization. Mixup and CutMix are applied per batch in train.py.
Evaluation: resize to 256 (bicubic), center crop 224.
"""

from torchvision import transforms
from torchvision.transforms import autoaugment

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(img_size: int = 224, use_randaugment: bool = True,
                          ra_n: int = 2, ra_m: int = 9, crop_scale: tuple = (0.2, 1.0)):
    t = [
        transforms.RandomResizedCrop(img_size, scale=crop_scale,
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
    ]
    if use_randaugment and ra_n > 0:
        t.append(autoaugment.RandAugment(num_ops=ra_n, magnitude=ra_m))
    t.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    return transforms.Compose(t)


def build_eval_transform(img_size: int = 224, crop_pct: float = 0.875):
    resize = int(img_size / crop_pct)
    return transforms.Compose([
        transforms.Resize(resize, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
