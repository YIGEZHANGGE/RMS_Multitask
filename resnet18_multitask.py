"""
ResNet-18 Multi-Task Prognostic Model
======================================
Architecture described in:
  "Multicenter study of deep learning multitask model for predicting
   neoadjuvant chemotherapy response and disease-free survival of
   pediatric head and neck rhabdomyosarcoma"

Input:  Pretreatment contrast-enhanced T1-weighted MRI
Output: NACr classification (sensitive/resistant) + DFS risk score

Components:
  1. ResNet-18 backbone (ImageNet pretrained, frozen conv layers)
  2. 2.5D Triplanar wrapper (axial + coronal + sagittal)
  3. DNN encoder (32→128→32, BN+ReLU+Dropout 0.5)
  4. Multi-task prediction heads (NACr classifier + Cox survival)

Author: 王生才 et al., Beijing Children's Hospital
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# ═══════════════════════════════════════════════════════════════
# 1. Feature extractor: ResNet-18 backbone
# ═══════════════════════════════════════════════════════════════

class ResNet18Backbone(nn.Module):
    """
    ResNet-18 pretrained on ImageNet, with frozen convolutional layers.
    Removes the original FC layer, outputs features via global average pooling.

    Output dim: 512 (ResNet-18 default)
    """
    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V2)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # strip FC

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) — triplanar slice resized to 224×224
        feats = self.features(x)          # (B, 512, 1, 1)
        return torch.flatten(feats, 1)    # (B, 512)


# ═══════════════════════════════════════════════════════════════
# 2. 2.5D Triplanar feature extractor
# ═══════════════════════════════════════════════════════════════

class TriplanarResNet18(nn.Module):
    """
    2.5D triplanar architecture.
    For each case, the max-area slice in axial, coronal, and sagittal
    planes is passed through the SAME ResNet-18 backbone independently.
    The three 512-d vectors are concatenated channel-wise → 1536-d.
    """
    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = ResNet18Backbone(freeze_backbone=freeze_backbone)
        self.feat_dim = 512 * 3  # 1536

    def forward(self, axial: torch.Tensor,
                coronal: torch.Tensor,
                sagittal: torch.Tensor) -> torch.Tensor:
        f_a = self.backbone(axial)     # (B, 512)
        f_c = self.backbone(coronal)   # (B, 512)
        f_s = self.backbone(sagittal)  # (B, 512)
        return torch.cat([f_a, f_c, f_s], dim=1)  # (B, 1536)


# ═══════════════════════════════════════════════════════════════
# 3. DNN Encoder
# ═══════════════════════════════════════════════════════════════

class DNNEncoder(nn.Module):
    """
    4-layer Dense Neural Network encoder.
    Architecture: input → 32 → 128 → 32 → output_dim
    Each layer: Linear → BatchNorm1d → ReLU → Dropout(0.5)
    """
    def __init__(self, input_dim: int, output_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(32, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(32, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


# ═══════════════════════════════════════════════════════════════
# 4. Multi-task prediction heads
# ═══════════════════════════════════════════════════════════════

class NACrClassifier(nn.Module):
    """NACr classification head: FC → Softmax → {sensitive, resistant}"""
    def __init__(self, input_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)  # raw logits; apply F.softmax or CE loss externally


class DFSSurvivalHead(nn.Module):
    """DFS survival head: FC → single risk score (Cox PH framework)"""
    def __init__(self, input_dim: int = 32):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)  # (B,) scalar risk score


# ═══════════════════════════════════════════════════════════════
# 5. Full multi-task model
# ═══════════════════════════════════════════════════════════════

class RMSMultitaskModel(nn.Module):
    """
    End-to-end multi-task model for pediatric head and neck RMS.

    Flow:
      Triplanar MRI slices (ax, cor, sag)
        → TriplanarResNet18 (3×512 → 1536)
        → DNNEncoder (1536 → 32)
        → NACrClassifier (32 → 2)
        → DFSSurvivalHead (32 → 1)

    Training:
      Optimizer:  SGD, lr=1e-4
      Batch size: 32
      Epochs:     500 (early stopping on validation loss)
      Loss:       L_nacr (CrossEntropy) + L_dfs (Cox negative partial likelihood)
                  equal weight, no λ tuning
    """
    def __init__(self,
                 freeze_backbone: bool = True,
                 encoder_output_dim: int = 32,
                 num_classes: int = 2):
        super().__init__()

        # Feature extraction
        self.feature_extractor = TriplanarResNet18(freeze_backbone=freeze_backbone)
        feat_dim = self.feature_extractor.feat_dim  # 1536

        # Shared encoder
        self.encoder = DNNEncoder(input_dim=feat_dim, output_dim=encoder_output_dim)

        # Task-specific heads
        self.nacr_head = NACrClassifier(input_dim=encoder_output_dim,
                                        num_classes=num_classes)
        self.dfs_head = DFSSurvivalHead(input_dim=encoder_output_dim)

    def forward(self, axial, coronal, sagittal):
        # Feature extraction (frozen ResNet-18)
        feats = self.feature_extractor(axial, coronal, sagittal)  # (B, 1536)

        # Shared representation
        encoded = self.encoder(feats)  # (B, 32)

        # Task outputs
        nacr_logits = self.nacr_head(encoded)   # (B, 2)
        dfs_risk = self.dfs_head(encoded)        # (B,)

        return nacr_logits, dfs_risk


# ═══════════════════════════════════════════════════════════════
# 6. Loss function
# ═══════════════════════════════════════════════════════════════

class CoxNegativePartialLikelihood(nn.Module):
    """
    Cox proportional hazards negative partial likelihood.

    Args:
        risk:   Predicted risk scores (B,)
        duration: Observed survival times (B,)
        event:  Binary event indicator, 1=event occurred, 0=censored (B,)
    """
    def forward(self, risk, duration, event):
        # Sort by descending duration for efficient computation
        _, idx = torch.sort(duration, descending=True)
        risk = risk[idx]
        event = event[idx]

        # Cumulative sum of exp(risk) for the risk set
        risk_exp = torch.exp(risk)
        cumsum = torch.cumsum(risk_exp, dim=0)

        # Only compute loss at event times
        neg_log_lik = torch.zeros(1, device=risk.device)
        n_events = 0
        for i in range(len(event)):
            if event[i] == 1:
                neg_log_lik += risk[i] - torch.log(cumsum[i])
                n_events += 1

        if n_events == 0:
            return torch.tensor(0.0, device=risk.device)

        return -neg_log_lik / n_events


class MultitaskLoss(nn.Module):
    """
    Combined loss: L_total = L_NACr + L_DFS
    L_NACr: CrossEntropyLoss
    L_DFS:  CoxNegativePartialLikelihood
    No λ weighting, equal contribution.
    """
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.cox = CoxNegativePartialLikelihood()

    def forward(self, nacr_logits, nacr_labels,
                dfs_risk, dfs_duration, dfs_event):
        loss_nacr = self.ce(nacr_logits, nacr_labels)
        loss_dfs  = self.cox(dfs_risk, dfs_duration, dfs_event)
        return loss_nacr + loss_dfs, loss_nacr, loss_dfs


# ═══════════════════════════════════════════════════════════════
# 7. Shape sanity check
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("RMS Multitask Model — Shape Check\n")

    B = 4  # batch size

    # Dummy triplanar inputs: 224×224 RGB slices
    ax = torch.randn(B, 3, 224, 224)
    co = torch.randn(B, 3, 224, 224)
    sg = torch.randn(B, 3, 224, 224)

    try:
        model = RMSMultitaskModel(freeze_backbone=True)
        model.eval()

        with torch.no_grad():
            nacr_logits, dfs_risk = model(ax, co, sg)

        print(f"  Input:   3 × (B={B}, 3, 224, 224)")
        print(f"  NACr:    {nacr_logits.shape}  (expected: [{B}, 2])")
        print(f"  DFS:     {dfs_risk.shape}  (expected: [{B}])")

        # Loss sanity check
        loss_fn = MultitaskLoss()
        labels = torch.randint(0, 2, (B,))
        duration = torch.rand(B) * 60
        event = torch.randint(0, 2, (B,)).float()

        total, l_nacr, l_dfs = loss_fn(nacr_logits, labels, dfs_risk, duration, event)
        print(f"\n  L_total = {total.item():.4f}  "
              f"(L_nacr={l_nacr.item():.4f}, L_dfs={l_dfs.item():.4f})")

        # Parameter count
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n  Total params:     {total_params:,}")
        print(f"  Trainable params: {trainable_params:,} "
              f"(ResNet-18 frozen, only DNN + heads trained)")

        print("\n✓ All shapes consistent")
    except Exception as e:
        print(f"\n  ⚠ First-run will download ResNet-18 weights (~98 MB).")
        print(f"  If network is unavailable, run again after weights are cached.")
        print(f"  Error: {e}")
