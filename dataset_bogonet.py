"""
Bogonet 위험물 분류 Dataset (3-class: cut / danger / excluded)

팀 공통 image-level split(split02)을 소비. ProtoPFormer와 동일 데이터 → 모델 간 공정 비교.
폴더 구조(ImageFolder):
    <root>/crops_{expansion}_split/{train,val}/{cut,danger,excluded}/*.jpg
  - split02: image_id 단위 재-split (train/val 이미지 leakage 0, 검증됨).
  - crop expansion(0/10/25pct)은 동일 파일명 → expansion 인자만 바꿔 ablation 가능.

라벨: CLASS_NAMES 순서로 cut=0, danger=1, excluded=2 (알파벳순과도 일치).
인터페이스(class_counts / labels / 생성자)는 기존 data_loader_bogonet.py·run_bogonet_train.py 호환 유지.
"""
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class BogonetDataset(Dataset):
    """철스크랩 위험물 분류 (cut=0, danger=1, excluded=2) — 팀 split02 ImageFolder 소비.

    Args:
        root: classification_split 디렉토리 (crops_*_split/ 의 부모).
        split: 'train' | 'val'
        expansion: '0pct' | '10pct' | '25pct' (crops_{expansion}_split 사용)
        transform: torchvision transforms
    """

    CLASS_NAMES = ["cut", "danger", "excluded"]
    NUM_CLASSES = 3
    _EXTS = (".jpg", ".jpeg", ".png")

    def __init__(self, root: str, split: str = "train", expansion: str = "25pct", transform=None):
        assert split in ("train", "val"), "split은 'train'|'val' (test holdout 없음)"
        self.transform = transform
        split_dir = Path(root) / f"crops_{expansion}_split" / split
        assert split_dir.is_dir(), (
            f"split 디렉토리 없음: {split_dir} (팀 공통 split02 경로 확인)"
        )

        self.samples = []  # (절대경로, label)
        for label, cls in enumerate(self.CLASS_NAMES):   # 라벨 순서 명시 고정
            cls_dir = split_dir / cls
            assert cls_dir.is_dir(), f"클래스 디렉토리 없음: {cls_dir}"
            for fp in sorted(cls_dir.iterdir()):
                if fp.suffix.lower() in self._EXTS:
                    self.samples.append((fp, label))
        self.labels = [lb for _, lb in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def class_counts(self) -> list[int]:
        c = Counter(self.labels)
        return [c[i] for i in range(self.NUM_CLASSES)]

    def get_class_names(self) -> list[str]:
        return self.CLASS_NAMES
