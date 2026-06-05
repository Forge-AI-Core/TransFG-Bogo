"""
Bogonet 위험물 분류용 DataLoader (TransFG 논문 설정 기준)
Cars/Aircraft data_loader 와 동일한 인터페이스 + 클래스 불균형 대응.

불균형(cut:danger:excluded ≈ 3.5:1.9:1) 대응:
  - 1차: WeightedRandomSampler (use_weighted_sampler=True)
  - ablation: class-weighted loss (get_class_weights() 가중치 활용)
"""
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, WeightedRandomSampler

from dataset_bogonet import BogonetDataset

try:
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    _BILINEAR = Image.BILINEAR


def get_bogonet_transforms(img_size: int = 448):
    train = transforms.Compose([
        transforms.Resize((600, 600), _BILINEAR),
        transforms.RandomCrop((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test = transforms.Compose([
        transforms.Resize((600, 600), _BILINEAR),
        transforms.CenterCrop((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train, test


def get_class_weights(trainset, scheme: str = "inverse") -> torch.Tensor:
    """클래스 불균형 가중치 (class-weighted CE / Focal alpha 등 ablation 용).

    scheme:
      'inverse'      → n_total / (n_class * num_classes)  (평균 1 정규화)
      'inverse_sqrt' → 위의 sqrt (덜 공격적)
    """
    counts = torch.tensor(trainset.class_counts(), dtype=torch.float)
    n_total = counts.sum()
    w = n_total / (counts * len(counts))
    if scheme == "inverse_sqrt":
        w = w.sqrt()
    return w / w.mean()


def get_bogonet_loaders(
    data_root: str,
    train_batch_size: int = 8,
    eval_batch_size: int = 8,
    img_size: int = 448,
    num_workers: int = 16,
    expansion: str = "25pct",
    use_weighted_sampler: bool = False,
):
    train_tf, eval_tf = get_bogonet_transforms(img_size)
    trainset = BogonetDataset(root=data_root, split="train", expansion=expansion, transform=train_tf)
    valset   = BogonetDataset(root=data_root, split="val",   expansion=expansion, transform=eval_tf)

    if use_weighted_sampler:
        counts = torch.tensor(trainset.class_counts(), dtype=torch.float)
        per_class_w = 1.0 / counts
        sample_w = [per_class_w[lb] for lb in trainset.labels]
        train_sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
    else:
        train_sampler = RandomSampler(trainset)

    train_loader = DataLoader(
        trainset,
        sampler=train_sampler,
        batch_size=train_batch_size,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        valset,
        sampler=SequentialSampler(valset),
        batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    return train_loader, val_loader, trainset, valset
