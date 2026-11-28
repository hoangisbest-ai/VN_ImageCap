"""CaptionDataset theo G4 (HUONG_DAN_B ngày 3)."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def find_feature_file(feat_roots, encoder: str, dataset: str) -> Path:
    """Tìm <feat_root>/<encoder>/<dataset>.npy lần lượt trong từng thư mục (G2)."""
    roots = [feat_roots] if isinstance(feat_roots, (str, Path)) else list(feat_roots)
    for root in roots:
        path = Path(root) / encoder / f"{dataset}.npy"
        if path.exists():
            return path
    raise FileNotFoundError(f"Không thấy {encoder}/{dataset}.npy trong {roots}")


class CaptionDataset(Dataset):
    """mode "train": mỗi mẫu là một cặp (ảnh, câu). mode "eval": mỗi mẫu là một ảnh."""

    def __init__(self, split: str, encoder: str, tokenizer, paths: dict, mode: str, max_len: int = 32):
        if mode not in ("train", "eval"):
            raise ValueError(f"mode phải là train hoặc eval, nhận {mode}")
        self.split, self.mode, self.max_len, self.tokenizer = split, mode, max_len, tokenizer
        dataset = split.rsplit("_", 1)[0]

        ann_path = Path(paths["data_root"]) / "annotations" / f"{split}.json"
        with open(ann_path, encoding="utf-8") as f:
            ann = json.load(f)

        self.feat_path = find_feature_file(paths["feat_root"], encoder, dataset)
        with open(self.feat_path.with_suffix(".ids.json"), encoding="utf-8") as f:
            row_of = {str(i): r for r, i in enumerate(json.load(f))}
        arr = np.load(self.feat_path, mmap_mode="r")
        self.feat_dim = int(arr.shape[-1])
        del arr
        self._feats = None  # mở lại trong từng worker, tránh pickle cả mảng

        image_ids = [str(im["id"]) for im in ann["images"]]
        missing = [i for i in image_ids if i not in row_of]
        if missing:
            raise KeyError(f"{len(missing)} ảnh của {split} không có đặc trưng trong {self.feat_path}, ví dụ {missing[:3]}")

        self.refs: Dict[str, List[str]] = {}
        for a in ann["annotations"]:
            self.refs.setdefault(str(a["image_id"]), []).append(a["caption"])

        if mode == "train":
            bos, eos = tokenizer.bos_id, tokenizer.eos_id
            self.items = [
                (row_of[str(a["image_id"])], [bos] + tokenizer.encode(a["caption"])[: max_len - 2] + [eos])
                for a in ann["annotations"]
            ]
        else:
            self.items = [(row_of[i], i) for i in image_ids if i in self.refs]

    @property
    def feats(self):
        if self._feats is None:
            self._feats = np.load(self.feat_path, mmap_mode="r")
        return self._feats

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx):
        row, value = self.items[idx]
        feats = torch.from_numpy(np.asarray(self.feats[row], dtype=np.float32))
        if self.mode == "train":
            return feats, torch.tensor(value, dtype=torch.long)
        return feats, value

    def collate(self, batch):
        feats = torch.stack([b[0] for b in batch])
        if self.mode == "train":
            tokens = pad_sequence([b[1] for b in batch], batch_first=True, padding_value=self.tokenizer.pad_id)
            return {"feats": feats, "tokens": tokens}
        return {"feats": feats, "image_ids": [b[1] for b in batch]}

    def references(self) -> Dict[str, List[str]]:
        """{image_id: [câu gốc, …]} cho các ảnh của split."""
        if self.mode == "eval":
            return {i: self.refs[i] for _, i in self.items}
        return dict(self.refs)
