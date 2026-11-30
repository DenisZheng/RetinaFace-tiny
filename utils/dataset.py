from pathlib import Path

import cv2
import numpy as np

import torch
import torch.utils.data as data


class WiderFaceDetection(data.Dataset):
    def __init__(self, root: str, transform=None, *, allow_bbox_only=False, skip_empty=False):
        self.root = Path(root)
        self.transform = transform
        self.image_paths = []
        self.words = []
        self._parse_labels(allow_bbox_only, skip_empty)

    def _parse_labels(self, allow_bbox_only, skip_empty):
        label_file = self.root / 'label.txt'
        allowed_fields = (4, 19, 20) if allow_bbox_only else (19, 20)
        labels = None
        with label_file.open(encoding='utf-8-sig') as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                if line.startswith('#'):
                    name = line[1:].strip()
                    if not name:
                        raise ValueError(f"{label_file}:{lineno}: missing image path")
                    self.image_paths.append(self.root / 'images' / name)
                    labels = []
                    self.words.append(labels)
                    continue

                if labels is None:
                    raise ValueError(f"{label_file}:{lineno}: label before image header")
                try:
                    fields = [float(x) for x in line.split()]
                except ValueError as exc:
                    raise ValueError(f"{label_file}:{lineno}: invalid annotation") from exc
                if len(fields) not in allowed_fields or not np.isfinite(fields).all():
                    raise ValueError(f"{label_file}:{lineno}: expected {allowed_fields} finite fields")
                # WIDER FACE 可带零面积框；它们不能用于 IoU 或框编码。
                if fields[2] > 0 and fields[3] > 0:
                    labels.append(fields)

        if skip_empty:
            records = [(path, labels) for path, labels in zip(self.image_paths, self.words) if labels]
            self.image_paths = [path for path, _ in records]
            self.words = [labels for _, labels in records]
        if not self.image_paths:
            raise ValueError(f"No usable image records in {label_file}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        labels = self.words[index]
        target = np.empty((len(labels), 15), dtype=np.float32)
        for row, label in zip(target, labels):
            x, y, w, h = label[:4]
            row[:4] = x, y, x + w, y + h
            if len(label) == 4:
                row[4:] = -1
            else:
                # 跳过每点 visibility；仍以首个关键点 x < 0 表示没有关键点监督。
                row[4:14] = [label[i] for i in (4, 5, 7, 8, 10, 11, 13, 14, 16, 17)]
                row[14] = 1 if label[4] >= 0 else -1

        if self.transform is not None:
            image, target = self.transform(image, target)
        return torch.from_numpy(image), target

    @staticmethod
    def collate_fn(batch):
        images = []
        targets = []
        # Iterate over each data sample in the batch
        for image, target in batch:
            images.append(image)
            targets.append(torch.from_numpy(target).float())

        return torch.stack(images, 0), targets
