from __future__ import annotations

import io
import os
import logging
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageFile

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import PreTrainedTokenizer
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger(__name__)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

PLACEHOLDER_IMAGE = torch.zeros(3, 224, 224)

class FakeNewsDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 256,
        image_dir: str | Path | None = None,
        transform: Callable | None = None,
        text_col: str = "text",
        image_col: str = "image_path",
        label_col: str = "label",
        cache_images: bool = False,
        url_timeout: int = 5,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_dir = Path(image_dir) if image_dir else None
        self.transform = transform if transform is not None else VAL_TRANSFORM
        self.text_col = text_col
        self.image_col = image_col
        self.label_col = label_col
        self.cache_images = cache_images
        self.url_timeout = url_timeout
        self._img_cache: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        real = (self.df[self.label_col] == 0).sum()
        fake = (self.df[self.label_col] == 1).sum()
        return f"FakeNewsDataset(n={len(self.df)}, real={real}, fake={fake})"

    def _load_image(self, path_or_url: str | float | None) -> torch.Tensor:
        if path_or_url is None or (isinstance(path_or_url, float) and np.isnan(path_or_url)):
            return PLACEHOLDER_IMAGE.clone()

        key = str(path_or_url)
        if self.cache_images and key in self._img_cache:
            return self._img_cache[key]

        try:
            if key.startswith("http://") or key.startswith("https://"):
                resp = requests.get(key, timeout=self.url_timeout)
                resp.raise_for_status()
                pil_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            else:
                full = (self.image_dir / key) if self.image_dir else Path(key)
                pil_img = Image.open(full).convert("RGB")

            tensor = self.transform(pil_img)

            if self.cache_images:
                self._img_cache[key] = tensor
            return tensor

        except Exception as exc:
            logger.debug(f"Image load failed for '{key}': {exc}")
            return PLACEHOLDER_IMAGE.clone()

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        text = str(row.get(self.text_col, ""))
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        token_type_ids = enc.get(
            "token_type_ids",
            torch.zeros(self.max_length, dtype=torch.long),
        )
        if isinstance(token_type_ids, torch.Tensor) and token_type_ids.dim() == 2:
            token_type_ids = token_type_ids.squeeze(0)

        image_path = row.get(self.image_col, None)
        image = self._load_image(image_path)

        label = torch.tensor(int(row[self.label_col]), dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "image": image,
            "label": label,
        }


def load_fakenewsnet(data_path: str, split_ratios=(0.8, 0.1, 0.1)) -> tuple[pd.DataFrame, ...]:
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return _split_df(df, split_ratios)


def load_fakeddit(data_dir: str, split_ratios=(0.8, 0.1, 0.1)) -> tuple[pd.DataFrame, ...]:
    train_tsv = os.path.join(data_dir, "multimodal_train.tsv")
    val_tsv   = os.path.join(data_dir, "multimodal_validate.tsv")
    test_tsv  = os.path.join(data_dir, "multimodal_test_public.tsv")

    def _read(path):
        df = pd.read_csv(path, sep="\t")
        df = df.rename(columns={
            "clean_title": "text",
            "image_url": "image_path",
            "2_way_label": "label",
        })
        return df[["text", "image_path", "label"]].dropna(subset=["text"])

    if os.path.exists(train_tsv):
        return _read(train_tsv), _read(val_tsv), _read(test_tsv)

    single = os.path.join(data_dir, "all_samples.csv")
    df = pd.read_csv(single)
    df = df.rename(columns={"clean_title": "text", "image_url": "image_path",
                             "2_way_label": "label"})
    return _split_df(df[["text", "image_path", "label"]].dropna(subset=["text"]),
                     split_ratios)


def _split_df(df: pd.DataFrame, ratios=(0.8, 0.1, 0.1)) -> tuple[pd.DataFrame, ...]:
    from sklearn.model_selection import train_test_split

    tr_ratio, va_ratio, _ = ratios
    train_df, tmp = train_test_split(df, test_size=(1 - tr_ratio),
                                     stratify=df["label"], random_state=42)
    val_size = va_ratio / (1 - tr_ratio)
    val_df, test_df = train_test_split(tmp, test_size=(1 - val_size),
                                       stratify=tmp["label"], random_state=42)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 16,
    max_length: int = 256,
    image_dir: str | None = None,
    num_workers: int = 4,
    balance_train: bool = True,
    cache_images: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = FakeNewsDataset(
        train_df, tokenizer, max_length=max_length,
        image_dir=image_dir, transform=TRAIN_TRANSFORM,
        cache_images=cache_images,
    )
    val_ds = FakeNewsDataset(
        val_df, tokenizer, max_length=max_length,
        image_dir=image_dir, transform=VAL_TRANSFORM,
        cache_images=cache_images,
    )
    test_ds = FakeNewsDataset(
        test_df, tokenizer, max_length=max_length,
        image_dir=image_dir, transform=VAL_TRANSFORM,
        cache_images=cache_images,
    )

    train_sampler = None
    if balance_train:
        labels = train_df["label"].values
        class_counts = np.bincount(labels)
        weights = 1.0 / class_counts[labels]
        train_sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(weights),
            num_samples=len(labels),
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader

def generate_demo_csv(output_path: str = "data/demo_dataset.csv", n: int = 500) -> None:
    import random

    REAL_TEMPLATES = [
        "Scientists confirm that {topic} significantly impacts {outcome} according to a peer-reviewed study.",
        "The government released data showing {topic} has led to improvements in {outcome}.",
        "Researchers at {university} published findings on {topic} in the journal {journal}.",
        "A new policy on {topic} was passed with bipartisan support, aiming to improve {outcome}.",
        "The latest census data shows {topic} trends correlating with {outcome} nationwide.",
    ]
    FAKE_TEMPLATES = [
        "BREAKING: Secret documents PROVE {topic} is a HOAX designed to control {outcome}!",
        "They don't want you to know! {topic} CAUSES {outcome} — share before it's deleted!",
        "SHOCKING: {university} scientists ADMIT {topic} is fake — mainstream media covers it up!",
        "EXCLUSIVE LEAK: Government paying celebrities to hide truth about {topic} and {outcome}!",
        "BOMBSHELL: {topic} REVERSED! Deep state caught lying about {outcome} for years!",
    ]
    TOPICS = ["climate change", "vaccines", "5G towers", "election security",
              "AI regulation", "water fluoridation", "solar power", "immigration"]
    OUTCOMES = ["public health", "the economy", "national security",
                "children's development", "social stability", "financial markets"]
    UNIVERSITIES = ["MIT", "Stanford", "Harvard", "Oxford", "Cambridge"]
    JOURNALS = ["Nature", "Science", "The Lancet", "NEJM"]

    rows = []
    for _ in range(n):
        label = random.randint(0, 1)
        tmpl = random.choice(FAKE_TEMPLATES if label else REAL_TEMPLATES)
        text = tmpl.format(
            topic=random.choice(TOPICS),
            outcome=random.choice(OUTCOMES),
            university=random.choice(UNIVERSITIES),
            journal=random.choice(JOURNALS),
        )
        rows.append({"text": text, "image_path": None, "label": label})

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    real = sum(1 for r in rows if r["label"] == 0)
    fake = n - real
    logger.info(f"Demo CSV saved to '{output_path}'  (real={real}, fake={fake})")