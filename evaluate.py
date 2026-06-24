from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import FakeNewsDataset, VAL_TRANSFORM
from model import MultimodalFakeNewsDetector
from train import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)

@torch.no_grad()
def run_evaluation(
    checkpoint_path: str,
    data_path: str,
    image_dir: str | None = None,
    output_dir: str = "reports",
    batch_size: int = 32,
    max_length: int = 256,
    num_workers: int = 4,
    text_col: str = "text",
    image_col: str = "image_path",
    label_col: str = "label",
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg  = ckpt.get("config", {})
    text_model = cfg.get("text_model", "bert-base-uncased")

    tokenizer = AutoTokenizer.from_pretrained(text_model)
    model = MultimodalFakeNewsDetector(
        text_model_name=text_model,
        projection_dim=cfg.get("projection_dim", 256),
        fusion_hidden_dim=cfg.get("fusion_hidden_dim", 512),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    logger.info(f"Model loaded (trained epoch {ckpt.get('epoch', '?')})")

    df = pd.read_csv(data_path).dropna(subset=[text_col, label_col])
    df[label_col] = df[label_col].astype(int)
    logger.info(f"Dataset: {len(df)} rows  "
                f"(real={( df[label_col]==0).sum()}, fake={(df[label_col]==1).sum()})")

    dataset = FakeNewsDataset(
        df, tokenizer, max_length=max_length,
        image_dir=image_dir, transform=VAL_TRANSFORM,
        text_col=text_col, image_col=image_col, label_col=label_col,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    all_logits, all_labels = [], []
    for batch in tqdm(loader, desc="Inference"):
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        ttype = batch["token_type_ids"].to(device)
        imgs  = batch["image"].to(device)
        lbls  = batch["label"]

        logits = model(ids, mask, ttype, imgs)
        all_logits.append(logits.cpu())
        all_labels.append(lbls)

    logits_cat = torch.cat(all_logits)
    labels_np  = torch.cat(all_labels).numpy()
    probs_np   = torch.softmax(logits_cat, dim=1).numpy()
    preds_np   = logits_cat.argmax(dim=1).numpy()

    metrics = compute_metrics(labels_np, preds_np, probs_np)

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"\n{metrics['classification_report']}")
    logger.info(f"Accuracy       : {metrics['accuracy']:.4f}")
    logger.info(f"F1  (weighted) : {metrics['f1_weighted']:.4f}")
    logger.info(f"F1  (macro)    : {metrics['f1_macro']:.4f}")
    logger.info(f"AUC-ROC        : {metrics['auc']:.4f}")
    logger.info(f"Precision (W)  : {metrics['precision_weighted']:.4f}")
    logger.info(f"Recall    (W)  : {metrics['recall_weighted']:.4f}")
    logger.info("\nPer-class:")
    for cls, v in metrics["per_class"].items():
        logger.info(f"  {cls:4s}  P={v['precision']:.3f}  R={v['recall']:.3f}  "
                    f"F1={v['f1']:.3f}  n={v['support']}")

    save_m = {k: v for k, v in metrics.items() if k not in {"classification_report", "roc"}}
    save_m["roc"] = metrics["roc"]
    json_path = out / "metrics.json"
    with open(json_path, "w") as f:
        json.dump(save_m, f, indent=2)
    logger.info(f"\nMetrics saved → {json_path}")

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained Fake News Detector")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--data_path",  required=True, help="CSV file to evaluate on")
    parser.add_argument("--image_dir",  default=None)
    parser.add_argument("--output_dir", default="reports")
    parser.add_argument("--batch_size", type=int,   default=32)
    parser.add_argument("--max_length", type=int,   default=256)
    parser.add_argument("--num_workers",type=int,   default=4)
    parser.add_argument("--text_col",   default="text")
    parser.add_argument("--image_col",  default="image_path")
    parser.add_argument("--label_col",  default="label")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers,
        text_col=args.text_col,
        image_col=args.image_col,
        label_col=args.label_col,
    )

if __name__ == "__main__":
    main()