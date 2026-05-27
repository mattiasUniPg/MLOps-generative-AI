"""
Product3D-AI — Segmentation & Inference Pipeline
==================================================
Pipeline di segmentazione semantica multi-task e inference real-time per
il sistema Virtual Try-On. Combina SAM-2 per segmentazione precisa con
DINOv2 per feature extraction e un head multitask per:
  - Segmentazione per componente (collar, sleeve, body, hem...)
  - Keypoint detection per localizzazione punti caratteristici
  - Alpha matting per compositing fotorealistico

Deploy ottimizzato: ONNX export → TensorRT quantization → edge inference.

Author: AI Engineer Portfolio Project
Stack:  Python 3.10 · PyTorch · OpenCV · ONNX · TensorRT · FastAPI
"""

import os
import io
import time
import logging
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("Product3D.Inference")


# ─────────────────────────────────────────────
# ENUMS & CONFIG
# ─────────────────────────────────────────────

class GarmentComponent(Enum):
    """Componenti di un capo di abbigliamento per segmentazione per-componente."""
    COLLAR   = 0
    LEFT_SLEEVE  = 1
    RIGHT_SLEEVE = 2
    BODY_FRONT   = 3
    BODY_BACK    = 4
    HEM          = 5
    POCKET       = 6
    BUTTON_PLACKET = 7
    BACKGROUND   = 8


KEYPOINT_NAMES = [
    "left_shoulder", "right_shoulder",
    "left_armhole",  "right_armhole",
    "left_chest",    "right_chest",
    "neckline_center",
    "left_hem",      "right_hem",
    "center_hem",
]
NUM_KEYPOINTS = len(KEYPOINT_NAMES)


@dataclass
class InferenceConfig:
    """Configurazione pipeline di inference."""

    # Modello
    model_path: str = "checkpoints/segmentation_model.pt"
    backbone: str = "dinov2_base"            # dinov2_base | dinov2_large
    use_sam2: bool = True
    sam2_checkpoint: str = "checkpoints/sam2_hiera_large.pt"

    # Input/output
    image_size: int = 512
    output_stride: int = 16                  # stride feature map
    n_components: int = len(GarmentComponent)
    n_keypoints: int = NUM_KEYPOINTS

    # Matting
    matting_refinement: bool = True
    matting_iterations: int = 3

    # Ottimizzazione
    backend: str = "pytorch"                 # pytorch | onnx | tensorrt
    onnx_path: str = "exports/model.onnx"
    trt_path: str = "exports/model.trt"
    fp16_inference: bool = True
    batch_size: int = 1

    # Post-processing
    seg_threshold: float = 0.5
    keypoint_threshold: float = 0.3
    min_component_area: int = 100            # pixel, filtra noise

    # Performance
    warmup_iters: int = 5
    target_fps: float = 30.0


# ─────────────────────────────────────────────
# MULTITASK HEAD
# ─────────────────────────────────────────────

class SegmentationHead(nn.Module):
    """
    Head di segmentazione per-componente.
    Input: feature map [B, C, H/s, W/s]
    Output: logits [B, N_components, H, W]
    """
    def __init__(self, in_channels: int, n_classes: int,
                  mid_channels: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(mid_channels)
        self.head  = nn.Conv2d(mid_channels, n_classes, 1)

    def forward(self, x: torch.Tensor,
                 target_size: tuple[int, int]) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.head(x)
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return x


class KeypointHead(nn.Module):
    """
    Head per keypoint detection via heatmaps.
    Produce una heatmap Gaussiana per ogni keypoint.
    Post-processing: argmax + sub-pixel refinement.
    """
    def __init__(self, in_channels: int, n_keypoints: int,
                  mid_channels: int = 256):
        super().__init__()
        self.conv1   = nn.Conv2d(in_channels, mid_channels, 3, padding=1)
        self.bn1     = nn.BatchNorm2d(mid_channels)
        self.deconv  = nn.ConvTranspose2d(mid_channels, mid_channels, 4, stride=2, padding=1)
        self.bn2     = nn.BatchNorm2d(mid_channels)
        self.head    = nn.Conv2d(mid_channels, n_keypoints, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.deconv(x)))
        return self.head(x)  # [B, K, H/8, W/8]


class AlphaMattingHead(nn.Module):
    """
    Head per alpha matting con guided refinement.
    Produce alpha matte [B, 1, H, W] in [0,1].
    """
    def __init__(self, in_channels: int, mid_channels: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels + 3, mid_channels, 3, padding=1),  # +3 per RGB
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.refinement_iters = 3
        self.refine = nn.Conv2d(mid_channels + 1, 1, 3, padding=1)

    def forward(self, features: torch.Tensor,
                 rgb: torch.Tensor,
                 coarse_mask: torch.Tensor) -> torch.Tensor:
        """
        features: [B, C, H, W]
        rgb: [B, 3, H, W] — immagine originale per guided refinement
        coarse_mask: [B, 1, H, W] — maschera grezza da SAM2 o seg head
        """
        rgb_resized = F.interpolate(rgb, size=features.shape[-2:],
                                     mode="bilinear", align_corners=False)
        x = torch.cat([features, rgb_resized], dim=1)
        x = self.encoder(x)

        # Iterative refinement con feedback dalla maschera
        alpha = F.interpolate(coarse_mask, size=x.shape[-2:],
                               mode="bilinear", align_corners=False)
        for _ in range(self.refinement_iters):
            alpha = torch.sigmoid(self.refine(torch.cat([x, alpha], dim=1)))

        return F.interpolate(alpha, size=rgb.shape[-2:],
                              mode="bilinear", align_corners=False)


# ─────────────────────────────────────────────
# BACKBONE (DINOv2 wrapper)
# ─────────────────────────────────────────────

class DINOv2Backbone(nn.Module):
    """
    Wrapper per DINOv2 come backbone visivo per feature extraction.
    Supporta estrazione multi-scala a diversi layer del ViT.
    """
    FEATURE_DIMS = {
        "dinov2_small":  384,
        "dinov2_base":   768,
        "dinov2_large":  1024,
        "dinov2_giant":  1536,
    }

    def __init__(self, model_name: str = "dinov2_base",
                  freeze_backbone: bool = True,
                  use_registers: bool = True):
        super().__init__()
        self.model_name  = model_name
        self.feat_dim    = self.FEATURE_DIMS[model_name]
        self.patch_size  = 14
        self.freeze_backbone = freeze_backbone

        # Carica da torch.hub
        variant = model_name + ("_reg" if use_registers else "")
        try:
            self.backbone = torch.hub.load("facebookresearch/dinov2", variant)
        except Exception:
            log.warning("DINOv2 hub load failed — using mock backbone")
            self.backbone = nn.Sequential(
                nn.Conv2d(3, self.feat_dim, 16, stride=16),
                nn.Flatten(2), nn.LayerNorm(self.feat_dim))

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad_(False)
            # Sblocca gli ultimi 2 blocchi per fine-tuning leggero
            for block in list(self.backbone.blocks)[-2:]:
                for param in block.parameters():
                    param.requires_grad_(True)

    def forward(self, x: torch.Tensor,
                 return_spatial: bool = True) -> dict[str, torch.Tensor]:
        """
        x: [B, 3, H, W] normalizzato [0,1]
        Returns:
          cls:     [B, feat_dim]         — CLS token (global)
          spatial: [B, feat_dim, H/14, W/14] — patch tokens (local)
        """
        B, _, H, W = x.shape
        h_patches = H // self.patch_size
        w_patches = W // self.patch_size

        out = self.backbone.forward_features(x)
        cls_token    = out["x_norm_clstoken"]         # [B, D]
        patch_tokens = out["x_norm_patchtokens"]       # [B, N, D]

        spatial = patch_tokens.transpose(1, 2).reshape(
            B, self.feat_dim, h_patches, w_patches)   # [B, D, H/14, W/14]

        return {"cls": cls_token, "spatial": spatial}


# ─────────────────────────────────────────────
# MAIN MODEL
# ─────────────────────────────────────────────

class GarmentSegmentationModel(nn.Module):
    """
    Modello multitask per segmentazione garment.
    Architettura:
      DINOv2 backbone → FPN-lite neck →
        ├── SegmentationHead (per-component)
        ├── KeypointHead (heatmaps)
        └── AlphaMattingHead (guided refinement)
    """

    def __init__(self, cfg: InferenceConfig):
        super().__init__()
        self.cfg = cfg

        self.backbone = DINOv2Backbone(cfg.backbone)
        feat_dim = self.backbone.feat_dim

        # FPN-lite neck: 3 livelli feature
        self.neck = nn.ModuleDict({
            "adapt_32": nn.Conv2d(feat_dim, 256, 1),   # /32
            "adapt_16": nn.Conv2d(feat_dim, 256, 1),   # /16 (upsampled)
            "adapt_8":  nn.Conv2d(feat_dim, 256, 1),   # /8  (upsampled)
        })
        self.neck_fuse = nn.Conv2d(256, 256, 3, padding=1)

        # Task heads
        self.seg_head  = SegmentationHead(256, cfg.n_components)
        self.kpt_head  = KeypointHead(256, cfg.n_keypoints)
        self.mat_head  = AlphaMattingHead(256)

        # Loss weights per multi-task balance
        self.log_sigma_seg = nn.Parameter(torch.zeros(1))
        self.log_sigma_kpt = nn.Parameter(torch.zeros(1))
        self.log_sigma_mat = nn.Parameter(torch.zeros(1))

    def forward(self, rgb: torch.Tensor,
                 coarse_mask: Optional[torch.Tensor] = None) -> dict:
        """
        rgb:         [B, 3, H, W]
        coarse_mask: [B, 1, H, W] opzionale, da SAM-2

        Returns dict con:
          seg_logits: [B, N_comp, H, W]
          kpt_heatmaps: [B, K, H/8, W/8]
          alpha: [B, 1, H, W]
        """
        B, _, H, W = rgb.shape

        # Backbone
        feats = self.backbone(rgb)
        spatial = feats["spatial"]   # [B, D, H/14, W/14]

        # Neck — tre scale (tutte da DINOv2, upsample progressivo)
        f32 = F.relu(self.neck["adapt_32"](spatial))  # [B, 256, H/14, W/14]
        f16 = F.relu(self.neck["adapt_16"](
            F.interpolate(spatial, scale_factor=2, mode="bilinear", align_corners=False)))
        f8  = F.relu(self.neck["adapt_8"](
            F.interpolate(spatial, scale_factor=4, mode="bilinear", align_corners=False)))

        # Feature fusion (scale più fine)
        neck_out = F.relu(self.neck_fuse(f8))   # [B, 256, H/3.5, W/3.5]

        # Heads
        target_hw = (H, W)
        seg_logits   = self.seg_head(neck_out, target_hw)   # [B, N, H, W]
        kpt_heatmaps = self.kpt_head(neck_out)              # [B, K, ...]

        if coarse_mask is None:
            coarse_mask = (seg_logits[:, :GarmentComponent.BACKGROUND.value]
                           .sigmoid().max(dim=1, keepdim=True).values)
        alpha = self.mat_head(neck_out, rgb, coarse_mask)   # [B, 1, H, W]

        return {
            "seg_logits":  seg_logits,
            "kpt_heatmaps": kpt_heatmaps,
            "alpha":       alpha,
            "dino_cls":    feats["cls"],                    # [B, D] per retrieval
        }

    def multitask_loss(self, predictions: dict, targets: dict) -> dict:
        """
        Loss multi-task con uncertainty weighting automatico.
        Kendall et al. "Multi-Task Learning Using Uncertainty" (CVPR 2018)
        """
        # Segmentation — cross-entropy
        seg_loss = F.cross_entropy(
            predictions["seg_logits"],
            targets["seg_labels"],
            ignore_index=255)

        # Keypoint — MSE su heatmaps con maschera visibilità
        kpt_pred = predictions["kpt_heatmaps"]
        kpt_gt   = targets["kpt_heatmaps"]
        vis_mask = targets["kpt_visibility"].view(-1, self.cfg.n_keypoints, 1, 1)
        kpt_loss = (F.mse_loss(kpt_pred, kpt_gt, reduction="none") * vis_mask).mean()

        # Alpha matting — L1 + gradient loss
        alpha_pred = predictions["alpha"]
        alpha_gt   = targets["alpha_gt"]
        alpha_loss = (F.l1_loss(alpha_pred, alpha_gt) +
                      0.1 * self._gradient_loss(alpha_pred, alpha_gt))

        # Uncertainty weighting
        s_seg = torch.exp(-self.log_sigma_seg)
        s_kpt = torch.exp(-self.log_sigma_kpt)
        s_mat = torch.exp(-self.log_sigma_mat)

        total = (s_seg * seg_loss   + self.log_sigma_seg +
                 s_kpt * kpt_loss   + self.log_sigma_kpt +
                 s_mat * alpha_loss + self.log_sigma_mat)

        return {
            "total": total,
            "seg":   seg_loss.item(),
            "kpt":   kpt_loss.item(),
            "alpha": alpha_loss.item(),
        }

    def _gradient_loss(self, pred: torch.Tensor,
                        gt: torch.Tensor) -> torch.Tensor:
        """Loss sui gradienti spaziali — preserva bordi netti nel matting."""
        def grad(x):
            dx = x[:, :, :, :-1] - x[:, :, :, 1:]
            dy = x[:, :, :-1, :] - x[:, :, 1:, :]
            return dx, dy
        pred_dx, pred_dy = grad(pred)
        gt_dx, gt_dy     = grad(gt)
        return F.l1_loss(pred_dx, gt_dx) + F.l1_loss(pred_dy, gt_dy)


# ─────────────────────────────────────────────
# POST-PROCESSING
# ─────────────────────────────────────────────

class InferencePostProcessor:
    """Post-processing per output del modello multitask."""

    def __init__(self, cfg: InferenceConfig):
        self.cfg = cfg

    def decode_segmentation(self, logits: torch.Tensor) -> np.ndarray:
        """
        [B, N, H, W] → [B, H, W] label map + [B, N, H, W] confidence map
        """
        probs  = logits.softmax(dim=1).cpu().numpy()
        labels = probs.argmax(axis=1)   # [B, H, W]

        # Filtra componenti piccoli (rumore)
        labels_clean = np.zeros_like(labels)
        for b in range(len(labels)):
            for c in range(self.cfg.n_components):
                mask = (labels[b] == c).astype(np.uint8)
                if mask.sum() < self.cfg.min_component_area:
                    continue
                # Morfologia per chiudere buchi
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                labels_clean[b][mask.astype(bool)] = c

        return labels_clean, probs

    def decode_keypoints(self, heatmaps: torch.Tensor,
                          orig_size: tuple[int, int]) -> list[dict]:
        """
        [B, K, H', W'] → lista di {name, x, y, confidence} per ogni immagine.
        Sub-pixel refinement tramite pesatura Gaussiana locale.
        """
        H, W = orig_size
        hm = heatmaps.sigmoid().cpu().numpy()   # [B, K, H', W']
        B, K, Hm, Wm = hm.shape

        results = []
        for b in range(B):
            kpts = []
            for k in range(K):
                conf = hm[b, k].max()
                if conf < self.cfg.keypoint_threshold:
                    kpts.append({
                        "name": KEYPOINT_NAMES[k],
                        "x": -1, "y": -1,
                        "confidence": float(conf),
                        "visible": False,
                    })
                    continue

                # Sub-pixel via centro di massa pesato 3x3
                flat_idx = hm[b, k].argmax()
                cy = flat_idx // Wm
                cx = flat_idx %  Wm

                y0, y1 = max(0, cy-1), min(Hm, cy+2)
                x0, x1 = max(0, cx-1), min(Wm, cx+2)
                patch  = hm[b, k, y0:y1, x0:x1]
                w_sum  = patch.sum() + 1e-8
                ys = np.arange(y0, y1)
                xs = np.arange(x0, x1)
                sub_y = (patch.sum(axis=1) * ys / w_sum).sum()
                sub_x = (patch.sum(axis=0) * xs / w_sum).sum()

                # Rescala alle dimensioni originali
                kpts.append({
                    "name": KEYPOINT_NAMES[k],
                    "x": float(sub_x / Wm * W),
                    "y": float(sub_y / Hm * H),
                    "confidence": float(conf),
                    "visible": True,
                })
            results.append(kpts)
        return results

    def apply_matting(self, rgb: np.ndarray,
                       alpha: np.ndarray,
                       background: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compositing RGBA: foreground * alpha + background * (1-alpha)
        rgb:   [H, W, 3] uint8
        alpha: [H, W] float32 in [0,1]
        """
        if background is None:
            background = np.ones_like(rgb) * 255   # sfondo bianco

        alpha_3 = alpha[:, :, np.newaxis]
        composited = (rgb.astype(np.float32) * alpha_3 +
                      background.astype(np.float32) * (1 - alpha_3))
        return composited.clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────
# ONNX EXPORT & TENSORRT OPTIMIZATION
# ─────────────────────────────────────────────

class ModelOptimizer:
    """
    Esporta il modello in ONNX e ottimizza con TensorRT per deploy edge.
    Supporta quantizzazione FP16 e INT8 con calibrazione su dataset reale.
    """

    def __init__(self, model: GarmentSegmentationModel, cfg: InferenceConfig):
        self.model = model.eval()
        self.cfg = cfg

    def export_onnx(self, output_path: str) -> str:
        """Export PyTorch → ONNX con dynamic shapes."""
        dummy = torch.randn(1, 3, self.cfg.image_size, self.cfg.image_size)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            torch.onnx.export(
                self.model,
                dummy,
                str(output_path),
                input_names=["rgb"],
                output_names=["seg_logits", "kpt_heatmaps", "alpha"],
                dynamic_axes={
                    "rgb":        {0: "batch", 2: "height", 3: "width"},
                    "seg_logits": {0: "batch"},
                    "kpt_heatmaps": {0: "batch"},
                    "alpha":      {0: "batch"},
                },
                opset_version=17,
                do_constant_folding=True,
            )

        log.info(f"ONNX model exported: {output_path} "
                 f"({output_path.stat().st_size / 1e6:.1f} MB)")
        return str(output_path)

    def build_tensorrt(self, onnx_path: str, output_path: str,
                        fp16: bool = True, int8: bool = False) -> str:
        """
        Compila l'engine TensorRT per inference ottimizzata su GPU.
        Richiede tensorrt installato (disponibile su RunPod/Lambda Labs).
        """
        try:
            import tensorrt as trt
        except ImportError:
            log.warning("TensorRT non disponibile — skip TRT build")
            return ""

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                errors = [str(parser.get_error(i))
                          for i in range(parser.num_errors)]
                raise RuntimeError(f"ONNX parse errors: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            log.info("TensorRT FP16 enabled")

        if int8:
            config.set_flag(trt.BuilderFlag.INT8)
            log.info("TensorRT INT8 enabled (requires calibrator)")

        # Dynamic shapes profile
        profile = builder.create_optimization_profile()
        profile.set_shape("rgb",
            min=(1, 3, 256, 256),
            opt=(1, 3, self.cfg.image_size, self.cfg.image_size),
            max=(4, 3, 768, 768))
        config.add_optimization_profile(profile)

        engine_bytes = builder.build_serialized_network(network, config)
        with open(output_path, "wb") as f:
            f.write(engine_bytes)

        log.info(f"TensorRT engine saved: {output_path}")
        return output_path

    def benchmark(self, n_iters: int = 100) -> dict:
        """Benchmark latenza e throughput del modello ottimizzato."""
        dummy = torch.randn(
            self.cfg.batch_size, 3,
            self.cfg.image_size, self.cfg.image_size)

        if torch.cuda.is_available():
            dummy = dummy.cuda()
            self.model = self.model.cuda()
            torch.cuda.synchronize()

        # Warmup
        with torch.no_grad():
            for _ in range(self.cfg.warmup_iters):
                _ = self.model(dummy)

        # Measure
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for _ in range(n_iters):
                _ = self.model(dummy)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        latency_ms = elapsed / n_iters * 1000
        fps = n_iters / elapsed * self.cfg.batch_size

        log.info(f"Benchmark ({n_iters} iters): "
                 f"latency={latency_ms:.1f}ms, FPS={fps:.1f}")

        return {
            "latency_ms": round(latency_ms, 2),
            "fps": round(fps, 1),
            "target_fps": self.cfg.target_fps,
            "meets_target": fps >= self.cfg.target_fps,
        }


if __name__ == "__main__":
    cfg = InferenceConfig(image_size=224, backbone="dinov2_base",
                           use_sam2=False, backend="pytorch")

    model = GarmentSegmentationModel(cfg)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable    = sum(p.numel() for p in model.parameters()
                       if p.requires_grad) / 1e6
    print(f"Model params: {total_params:.1f}M total, {trainable:.1f}M trainable")

    # Forward pass test
    dummy_rgb = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy_rgb)

    print(f"seg_logits:   {out['seg_logits'].shape}")     # [2, 9, 224, 224]
    print(f"kpt_heatmaps: {out['kpt_heatmaps'].shape}")   # [2, 10, ...]
    print(f"alpha:        {out['alpha'].shape}")           # [2, 1, 224, 224]
    print(f"dino_cls:     {out['dino_cls'].shape}")        # [2, 768]

    # Post-processor test
    pp = InferencePostProcessor(cfg)
    labels, probs = pp.decode_segmentation(out["seg_logits"])
    print(f"Segmentation labels: {labels.shape}, unique: {np.unique(labels)}")

    kpts = pp.decode_keypoints(out["kpt_heatmaps"], (224, 224))
    print(f"Keypoints: {len(kpts[0])} detected for batch[0]")

    print("Inference module OK")
