from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from dataset import (
    FakeNewsDataset,
    TRAIN_TRANSFORM,
    VAL_TRANSFORM,
    build_dataloaders,
    generate_demo_csv,
    load_fakeddit,
    load_fakenewsnet,
)
from model import MultimodalFakeNewsDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "dataset": "demo",            
    "data_path": "data/demo_dataset.csv",
    "image_dir": None,
    "text_col": "text",
    "image_col": "image_path",
    "label_col": "label",
    "text_model": "bert-base-uncased",
    "projection_dim": 256,
    "fusion_hidden_dim": 512,
    "dropout": 0.3,
    "freeze_bert_layers": 6,
    "batch_size": 16,
    "epochs": 10,
    "max_length": 256,
    "lr": 1e-4,
    "bert_lr": 2e-5,
    "weight_decay": 0.01,
    "num_workers": 4,
    "balance_train": True,
    "label_smoothing": 0.05,
    "warmup_ratio": 0.1,
    "grad_clip": 1.0,
    "patience": 3,
    "save_dir": "checkpoints",
    "seed": 42,
}

def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics(
    all_labels: np.ndarray,
    all_preds: np.ndarray,
    all_probs: np.ndarray,
) -> dict:
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=[0, 1], zero_division=0
    )
    try:
        auc_score = roc_auc_score(all_labels, all_probs[:, 1])
        fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
    except ValueError:
        auc_score = 0.0
        fpr, tpr = np.array([0, 1]), np.array([0, 1])

    accuracy = (all_preds == all_labels).mean()

    return {
        "accuracy": float(accuracy),
        "f1_weighted": float(f1_weighted),
        "f1_macro": float(f1_macro),
        "auc": float(auc_score),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "per_class": {
            "Real": {
                "precision": float(per_class_p[0]),
                "recall": float(per_class_r[0]),
                "f1": float(per_class_f1[0]),
                "support": int(support[0]),
            },
            "Fake": {
                "precision": float(per_class_p[1]),
                "recall": float(per_class_r[1]),
                "f1": float(per_class_f1[1]),
                "support": int(support[1]),
            },
        },
        "classification_report": classification_report(
            all_labels, all_preds, target_names=["Real", "Fake"]
        ),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }

class Trainer:
    def __init__(self, config: dict):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(config["seed"])
        logger.info(f"Device: {self.device}")

        self.save_dir = Path(config["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self._setup_data()
        self._setup_model()
        self._setup_training()

        self.history: dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "val_f1": [], "val_auc": [], "val_acc": [],
        }
        self.best_val_f1 = 0.0
        self.patience_counter = 0

    def _setup_data(self) -> None:
        cfg = self.cfg
        dataset = cfg["dataset"].lower()

        if dataset == "demo":
            if not os.path.exists(cfg["data_path"]):
                generate_demo_csv(cfg["data_path"], n=1000)
            train_df, val_df, test_df = self._split_csv(cfg["data_path"])
        elif dataset == "fakenewsnet":
            train_df, val_df, test_df = load_fakenewsnet(cfg["data_path"])
        elif dataset == "fakeddit":
            train_df, val_df, test_df = load_fakeddit(cfg["data_path"])
        else:
            train_df, val_df, test_df = self._split_csv(cfg["data_path"])

        self.tokenizer = AutoTokenizer.from_pretrained(cfg["text_model"])

        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(
            train_df, val_df, test_df,
            tokenizer=self.tokenizer,
            batch_size=cfg["batch_size"],
            max_length=cfg["max_length"],
            image_dir=cfg.get("image_dir"),
            num_workers=cfg["num_workers"],
            balance_train=cfg.get("balance_train", True),
        )

        logger.info(
            f"Data  train={len(self.train_loader.dataset):,}  "
            f"val={len(self.val_loader.dataset):,}  "
            f"test={len(self.test_loader.dataset):,}"
        )

    @staticmethod
    def _split_csv(path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        from sklearn.model_selection import train_test_split
        df = pd.read_csv(path).dropna(subset=["text", "label"])
        df["label"] = df["label"].astype(int)
        train_df, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
        val_df, test_df = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=42)
        return (train_df.reset_index(drop=True),
                val_df.reset_index(drop=True),
                test_df.reset_index(drop=True))

    def _setup_model(self) -> None:
        cfg = self.cfg
        self.model = MultimodalFakeNewsDetector(
            text_model_name=cfg["text_model"],
            projection_dim=cfg["projection_dim"],
            fusion_hidden_dim=cfg["fusion_hidden_dim"],
            dropout=cfg["dropout"],
            freeze_bert_layers=cfg.get("freeze_bert_layers", 6),
        ).to(self.device)

        counts = self.model.count_parameters()
        logger.info(
            f"Model  total={counts['total']:,}  "
            f"trainable={counts['trainable']:,}  "
            f"frozen={counts['frozen']:,}"
        )

    def _setup_training(self) -> None:
        cfg = self.cfg
        total_steps = len(self.train_loader) * cfg["epochs"]
        warmup_steps = int(cfg.get("warmup_ratio", 0.1) * total_steps)

        param_groups = self.model.get_param_groups(
            bert_lr=cfg.get("bert_lr", 2e-5),
            base_lr=cfg.get("lr", 1e-4),
        )
        self.optimizer = AdamW(param_groups, weight_decay=cfg.get("weight_decay", 0.01))
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=cfg.get("label_smoothing", 0.0)
        )

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        bar = tqdm(self.train_loader, desc="  train", leave=False)

        for batch in bar:
            ids   = batch["input_ids"].to(self.device)
            mask  = batch["attention_mask"].to(self.device)
            ttype = batch["token_type_ids"].to(self.device)
            imgs  = batch["image"].to(self.device)
            lbls  = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(ids, mask, ttype, imgs)
            loss = self.criterion(logits, lbls)
            loss.backward()

            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.get("grad_clip", 1.0)
            )
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader, desc: str = "eval") -> dict:
        self.model.eval()
        all_logits, all_labels = [], []
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"  {desc}", leave=False):
            ids   = batch["input_ids"].to(self.device)
            mask  = batch["attention_mask"].to(self.device)
            ttype = batch["token_type_ids"].to(self.device)
            imgs  = batch["image"].to(self.device)
            lbls  = batch["label"].to(self.device)

            logits = self.model(ids, mask, ttype, imgs)
            loss = self.criterion(logits, lbls)
            total_loss += loss.item()

            all_logits.append(logits.cpu())
            all_labels.append(lbls.cpu())

        logits_cat = torch.cat(all_logits)
        labels_cat = torch.cat(all_labels).numpy()
        probs = torch.softmax(logits_cat, dim=1).numpy()
        preds = logits_cat.argmax(dim=1).numpy()

        metrics = compute_metrics(labels_cat, preds, probs)
        metrics["loss"] = total_loss / len(loader)
        return metrics

    def _save(self, epoch: int, metrics: dict) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_f1": metrics["f1_weighted"],
            "config": self.cfg,
        }
        torch.save(ckpt, self.save_dir / "best_model.pt")

    def _load_best(self) -> None:
        ckpt = torch.load(self.save_dir / "best_model.pt", map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Loaded best model from epoch {ckpt['epoch']} "
                    f"(val F1={ckpt['val_f1']:.4f})")

    def train(self) -> dict:
        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info("=" * 60)
        t0 = time.time()

        for epoch in range(1, self.cfg["epochs"] + 1):
            logger.info(f"\nEpoch {epoch}/{self.cfg['epochs']}")

            train_loss = self._train_epoch()
            val_metrics = self._evaluate(self.val_loader, desc="val")

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_f1"].append(val_metrics["f1_weighted"])
            self.history["val_auc"].append(val_metrics["auc"])
            self.history["val_acc"].append(val_metrics["accuracy"])

            logger.info(
                f"  train_loss={train_loss:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"val_f1={val_metrics['f1_weighted']:.4f}  "
                f"val_auc={val_metrics['auc']:.4f}  "
                f"val_acc={val_metrics['accuracy']:.4f}"
            )
            logger.info("\n" + val_metrics["classification_report"])

            if val_metrics["f1_weighted"] > self.best_val_f1:
                self.best_val_f1 = val_metrics["f1_weighted"]
                self._save(epoch, val_metrics)
                logger.info(f"  ✓ Best model saved (F1={self.best_val_f1:.4f})")
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                logger.info(
                    f"  No improvement ({self.patience_counter}/{self.cfg['patience']})"
                )
                if self.patience_counter >= self.cfg["patience"]:
                    logger.info("  Early stopping triggered.")
                    break

        elapsed = time.time() - t0
        logger.info(f"\nTraining finished in {elapsed/60:.1f} min")

        logger.info("\n" + "=" * 60)
        logger.info("Final Test Evaluation")
        logger.info("=" * 60)
        self._load_best()
        test_metrics = self._evaluate(self.test_loader, desc="test")

        logger.info(f"\n{test_metrics['classification_report']}")
        logger.info(f"  Test F1 (weighted)  : {test_metrics['f1_weighted']:.4f}")
        logger.info(f"  Test F1 (macro)     : {test_metrics['f1_macro']:.4f}")
        logger.info(f"  Test AUC-ROC        : {test_metrics['auc']:.4f}")
        logger.info(f"  Test Accuracy       : {test_metrics['accuracy']:.4f}")
        logger.info("\nPer-class metrics:")
        for cls, vals in test_metrics["per_class"].items():
            logger.info(
                f"  {cls:4s}  P={vals['precision']:.3f}  "
                f"R={vals['recall']:.3f}  F1={vals['f1']:.3f}  "
                f"n={vals['support']}"
            )

        metrics_to_save = {k: v for k, v in test_metrics.items()
                           if k not in {"classification_report", "roc"}}
        metrics_to_save["roc"] = test_metrics["roc"]
        with open(self.save_dir / "test_metrics.json", "w") as f:
            json.dump(metrics_to_save, f, indent=2)

        with open(self.save_dir / "history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        return test_metrics

def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Fake News Detector")
    parser.add_argument("--config", type=str, help="Path to JSON config file")
    for key, val in DEFAULT_CONFIG.items():
        if isinstance(val, bool):
            parser.add_argument(f"--{key}", type=lambda x: x.lower() != "false",
                                default=None)
        elif val is not None:
            parser.add_argument(f"--{key}", type=type(val), default=None)
    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    if args.config:
        with open(args.config) as f:
            config.update(json.load(f))

    for key in DEFAULT_CONFIG:
        val = getattr(args, key, None)
        if val is not None:
            config[key] = val

    logger.info("Config:\n" + json.dumps(config, indent=2))
    trainer = Trainer(config)
    trainer.train()

if __name__ == "__main__":
    main()