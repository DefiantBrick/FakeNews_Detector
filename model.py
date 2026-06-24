import torch
import torch.nn as nn
from transformers import BertModel, AutoModel
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        projection_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # typically 768

        self.projection = nn.Sequential(
            nn.Linear(hidden_size, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_embedding)

class ImageEncoder(nn.Module):
    EFFICIENTNET_OUT_DIM = 1280  

    def __init__(
        self,
        projection_dim: int = 256,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)

        self.features = backbone.features   
        self.avgpool = backbone.avgpool     

        self.projection = nn.Sequential(
            nn.Linear(self.EFFICIENTNET_OUT_DIM, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, 224, 224)
        x = self.features(images)          
        x = self.avgpool(x)               
        x = x.flatten(1)                   
        return self.projection(x)          

class FusionClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class MultimodalFakeNewsDetector(nn.Module):
    def __init__(
        self,
        text_model_name: str = "bert-base-uncased",
        projection_dim: int = 256,
        fusion_hidden_dim: int = 512,
        num_classes: int = 2,
        dropout: float = 0.3,
        freeze_bert_layers: int = 6,
        text_only: bool = False,
        image_only: bool = False,
    ):
        super().__init__()
        self.text_only = text_only
        self.image_only = image_only

        if not image_only:
            self.text_encoder = TextEncoder(text_model_name, projection_dim, dropout)
            if freeze_bert_layers > 0:
                self._freeze_bert_layers(freeze_bert_layers)

        if not text_only:
            self.image_encoder = ImageEncoder(projection_dim, dropout)

        if text_only or image_only:
            fusion_input_dim = projection_dim
        else:
            fusion_input_dim = projection_dim * 2

        self.classifier = FusionClassifier(
            input_dim=fusion_input_dim,
            hidden_dim=fusion_hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )

    def _freeze_bert_layers(self, n: int) -> None:
        modules = [self.text_encoder.bert.embeddings]
        modules += list(self.text_encoder.bert.encoder.layer[:n])
        for module in modules:
            for param in module.parameters():
                param.requires_grad = False

    def get_param_groups(self, bert_lr: float = 2e-5, base_lr: float = 1e-4):
        bert_params = list(self.text_encoder.bert.parameters()) if not self.image_only else []
        other_params = [
            p for n, p in self.named_parameters()
            if "text_encoder.bert" not in n
        ]
        return [
            {"params": bert_params, "lr": bert_lr},
            {"params": other_params, "lr": base_lr},
        ]

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feature_parts = []

        if not self.image_only and input_ids is not None:
            text_feat = self.text_encoder(input_ids, attention_mask, token_type_ids)
            feature_parts.append(text_feat)

        if not self.text_only and images is not None:
            img_feat = self.image_encoder(images)
            feature_parts.append(img_feat)

        if not feature_parts:
            raise ValueError("At least one input (text or image) is required.")

        fused = torch.cat(feature_parts, dim=-1) if len(feature_parts) > 1 else feature_parts[0]
        return self.classifier(fused)

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}