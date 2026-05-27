"""
Product3D-AI — LoRA Fine-Tuning Module
========================================
Fine-tuning di modelli generativi 3D (TRELLIS / Zero123++ based) con
LoRA (Low-Rank Adaptation) su dataset di prodotti specifici.

Architettura:
  - Base model: DiT (Diffusion Transformer) pre-addestrato su ShapeNet/Objaverse
  - LoRA applicato agli attention layers del transformer (Q, K, V, Out projections)
  - Training con mixed precision BF16 su GPU cloud (RunPod / Lambda Labs)
  - Experiment tracking con Weights & Biases + MLFlow
  - Checkpoint saving con Hugging Face Hub integration

Reference:
  - LoRA: https://arxiv.org/abs/2106.09685
  - TRELLIS: Microsoft Research (2024)
  - Zero123++: Shi et al. (2023)

Author: AI Engineer Portfolio Project
Stack:  Python 3.10 · PyTorch 2.x · PEFT · Diffusers · W&B · MLFlow
"""

import os
import math
import logging
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    logging.warning("PEFT not installed — LoRA disabled. pip install peft")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

log = logging.getLogger("Product3D.Training")


# ─────────────────────────────────────────────
# TRAINING CONFIG
# ─────────────────────────────────────────────

@dataclass
class LoRAConfig:
    """Parametri LoRA per il fine-tuning."""
    r: int = 16                          # rank della decomposizione
    lora_alpha: int = 32                 # scaling factor = alpha/r
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "out_proj",
        "fc1", "fc2"                     # MLP layers nel DiT
    ])
    lora_dropout: float = 0.05
    bias: str = "none"                   # "none" | "all" | "lora_only"
    use_rslora: bool = True              # Rank-Stabilized LoRA (migliore convergenza)


@dataclass
class TrainingConfig:
    """Configurazione completa del training."""

    # Modello base
    base_model_id: str = "stabilityai/stable-zero123"
    output_dir: str = "checkpoints/product3d-lora"
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # Dati
    data_root: str = "data"
    batch_size: int = 4
    num_workers: int = 4
    image_size: int = 256
    n_views: int = 32
    conditioning_views: int = 1
    target_views: int = 4

    # Training
    num_epochs: int = 50
    warmup_steps: int = 500
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    accumulation_steps: int = 4          # gradient accumulation
    mixed_precision: str = "bf16"        # "no" | "fp16" | "bf16"

    # Scheduler
    lr_scheduler: str = "cosine"        # "cosine" | "linear" | "constant"
    min_lr_ratio: float = 0.1

    # Checkpointing
    save_every_n_steps: int = 500
    eval_every_n_steps: int = 200
    keep_last_n_checkpoints: int = 3
    push_to_hub: bool = False
    hub_model_id: str = ""

    # MLOps
    use_wandb: bool = True
    wandb_project: str = "product3d-lora"
    use_mlflow: bool = True
    mlflow_experiment: str = "product3d-finetuning"

    # Hardware
    seed: int = 42
    compile_model: bool = False          # torch.compile (PyTorch 2.x)


# ─────────────────────────────────────────────
# DIFFUSION LOSS (simplified noise prediction)
# ─────────────────────────────────────────────

class DiffusionLoss(nn.Module):
    """
    Loss per il training del modello di diffusione 3D.
    Combina:
    - MSE sul rumore predetto (v-prediction o noise-prediction)
    - Perceptual loss sulle viste target (LPIPS-like)
    - Depth consistency loss tra viste multiple
    """

    def __init__(self, prediction_type: str = "v_prediction"):
        super().__init__()
        self.prediction_type = prediction_type

    def noise_loss(self, pred: torch.Tensor,
                    target: torch.Tensor,
                    timesteps: torch.Tensor,
                    weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """MSE loss pesata per timestep (SNR weighting)."""
        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss.mean(dim=list(range(1, loss.ndim)))   # mean per sample

        if weights is not None:
            loss = loss * weights

        return loss.mean()

    def depth_consistency_loss(self, depth_pred: torch.Tensor,
                                 depth_gt: torch.Tensor,
                                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Scale-invariant depth loss (BerHu/reverse Huber).
        Robusto a ambiguità di scala nelle depth maps.
        """
        if mask is not None:
            depth_pred = depth_pred * mask
            depth_gt   = depth_gt * mask

        diff = torch.abs(depth_pred - depth_gt)
        c = 0.2 * diff.max().detach()
        loss = torch.where(diff <= c, diff, (diff**2 + c**2) / (2 * c))
        return loss.mean()

    def forward(self, model_output: dict,
                 batch: dict,
                 timesteps: torch.Tensor) -> dict[str, torch.Tensor]:
        noise_pred   = model_output["noise_pred"]        # [B, V, C, H, W]
        noise_target = model_output["noise_target"]
        depth_pred   = model_output.get("depth_pred")

        losses = {}
        losses["noise"] = self.noise_loss(noise_pred, noise_target, timesteps)

        if depth_pred is not None:
            losses["depth"] = self.depth_consistency_loss(
                depth_pred, batch["target_depth"])
            losses["total"] = losses["noise"] + 0.1 * losses["depth"]
        else:
            losses["total"] = losses["noise"]

        return losses


# ─────────────────────────────────────────────
# LORA MODEL WRAPPER
# ─────────────────────────────────────────────

class LoRAModelWrapper(nn.Module):
    """
    Wrapper per applicare LoRA al modello base.
    Gestisce la configurazione PEFT e l'integrazione con il training loop.
    """

    def __init__(self, base_model: nn.Module, lora_cfg: LoRAConfig):
        super().__init__()
        self.lora_cfg = lora_cfg

        if PEFT_AVAILABLE:
            peft_config = LoraConfig(
                r=lora_cfg.r,
                lora_alpha=lora_cfg.lora_alpha,
                target_modules=lora_cfg.target_modules,
                lora_dropout=lora_cfg.lora_dropout,
                bias=lora_cfg.bias,
                use_rslora=lora_cfg.use_rslora,
                init_lora_weights="gaussian",
            )
            self.model = get_peft_model(base_model, peft_config)
            self.model.print_trainable_parameters()
        else:
            # Fallback: manual LoRA implementation
            log.warning("Using manual LoRA — install peft for full features")
            self.model = self._apply_manual_lora(base_model, lora_cfg)

    def _apply_manual_lora(self, model: nn.Module,
                             cfg: LoRAConfig) -> nn.Module:
        """Implementazione LoRA manuale per ambienti senza PEFT."""
        for name, module in model.named_modules():
            if any(t in name for t in cfg.target_modules):
                if isinstance(module, nn.Linear):
                    parent = self._get_parent(model, name)
                    attr_name = name.split(".")[-1]
                    lora_layer = LoRALinear(
                        module, r=cfg.r, alpha=cfg.lora_alpha,
                        dropout=cfg.lora_dropout)
                    setattr(parent, attr_name, lora_layer)
        return model

    def _get_parent(self, model: nn.Module, name: str) -> nn.Module:
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        return parent

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def param_efficiency(self) -> float:
        return self.trainable_params() / self.total_params() * 100


class LoRALinear(nn.Module):
    """
    Implementazione manuale di LoRA per un layer Linear.
    W' = W + (B @ A) * (alpha / r)
    """

    def __init__(self, original: nn.Linear, r: int = 16,
                  alpha: float = 32, dropout: float = 0.05):
        super().__init__()
        self.original = original
        self.r = r
        self.scaling = alpha / r

        # Congela i pesi originali
        for p in original.parameters():
            p.requires_grad_(False)

        in_f  = original.in_features
        out_f = original.out_features

        # Matrici LoRA: A ~ N(0, 1/r), B = 0 (init standard)
        self.lora_A = nn.Linear(in_f, r, bias=False)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        self.dropout = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out  = self.original(x)
        lora_out  = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_out + lora_out


# ─────────────────────────────────────────────
# EXPERIMENT TRACKER
# ─────────────────────────────────────────────

class ExperimentTracker:
    """
    Unified tracker per W&B + MLFlow.
    Astrae il logging in modo che il training loop non dipenda
    da quale tracker è attivo.
    """

    def __init__(self, cfg: TrainingConfig):
        self.cfg = cfg
        self._wandb_run = None
        self._mlflow_run = None
        self._step = 0

    def start(self, run_name: str, hparams: dict):
        if self.cfg.use_wandb and WANDB_AVAILABLE:
            self._wandb_run = wandb.init(
                project=self.cfg.wandb_project,
                name=run_name,
                config=hparams,
                resume="allow",
            )
            log.info(f"W&B run: {self._wandb_run.url}")

        if self.cfg.use_mlflow and MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.cfg.mlflow_experiment)
            self._mlflow_run = mlflow.start_run(run_name=run_name)
            mlflow.log_params(hparams)
            log.info(f"MLFlow run: {self._mlflow_run.info.run_id}")

    def log(self, metrics: dict, step: Optional[int] = None):
        s = step or self._step
        if self._wandb_run:
            wandb.log(metrics, step=s)
        if self._mlflow_run:
            mlflow.log_metrics(metrics, step=s)
        self._step = s + 1

    def log_model(self, path: str, name: str = "lora_weights"):
        if self._wandb_run:
            artifact = wandb.Artifact(name, type="model")
            artifact.add_dir(path)
            self._wandb_run.log_artifact(artifact)

    def finish(self):
        if self._wandb_run:
            self._wandb_run.finish()
        if self._mlflow_run:
            mlflow.end_run()


# ─────────────────────────────────────────────
# CHECKPOINT MANAGER
# ─────────────────────────────────────────────

class CheckpointManager:
    """Gestisce salvataggio/caricamento checkpoint con rolling window."""

    def __init__(self, output_dir: str, keep_last: int = 3):
        self.output_dir = Path(output_dir)
        self.keep_last = keep_last
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoints: list[Path] = []

    def save(self, state: dict, step: int, is_best: bool = False) -> Path:
        ckpt_path = self.output_dir / f"checkpoint_step{step:07d}.pt"
        torch.save(state, ckpt_path)
        self._checkpoints.append(ckpt_path)
        log.info(f"Saved checkpoint: {ckpt_path}")

        if is_best:
            best_path = self.output_dir / "best_model.pt"
            torch.save(state, best_path)
            log.info(f"New best model saved")

        # Rolling: elimina i più vecchi
        while len(self._checkpoints) > self.keep_last:
            old = self._checkpoints.pop(0)
            if old.exists() and "best" not in old.name:
                old.unlink()
                log.debug(f"Removed old checkpoint: {old}")

        return ckpt_path

    def load_latest(self, device: str = "cpu") -> Optional[dict]:
        ckpts = sorted(self.output_dir.glob("checkpoint_step*.pt"))
        if not ckpts:
            return None
        latest = ckpts[-1]
        log.info(f"Loading checkpoint: {latest}")
        return torch.load(latest, map_location=device, weights_only=True)


# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────

class Product3DTrainer:
    """
    Trainer principale per il fine-tuning LoRA del modello generativo 3D.

    Features:
    - Mixed precision training (BF16/FP16)
    - Gradient accumulation per simulare batch più grandi
    - Gradient clipping
    - LR scheduling con warmup cosine
    - Automatic resume da checkpoint
    - W&B + MLFlow tracking
    - Periodic evaluation e salvataggio best model
    """

    def __init__(self, model: nn.Module, cfg: TrainingConfig,
                  train_loader, val_loader=None):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Wrap con LoRA
        self.model = LoRAModelWrapper(model, cfg.lora).to(self.device)

        if cfg.compile_model and hasattr(torch, "compile"):
            log.info("Compiling model with torch.compile...")
            self.model = torch.compile(self.model)

        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.criterion    = DiffusionLoss()
        self.tracker      = ExperimentTracker(cfg)
        self.ckpt_manager = CheckpointManager(cfg.output_dir, cfg.keep_last_n_checkpoints)

        # Optimizer — solo parametri trainable (LoRA)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        # LR scheduler con warmup
        total_steps = cfg.num_epochs * len(train_loader) // cfg.accumulation_steps
        warmup_scheduler = LinearLR(
            self.optimizer, start_factor=0.01, total_iters=cfg.warmup_steps)
        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - cfg.warmup_steps,
            eta_min=cfg.learning_rate * cfg.min_lr_ratio)
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[cfg.warmup_steps])

        self.scaler = GradScaler(enabled=(cfg.mixed_precision == "fp16"))
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Precision context
        self._autocast_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "no":   torch.float32,
        }[cfg.mixed_precision]

        log.info(f"Trainer initialized on {self.device}")
        log.info(f"Trainable params: {self.model.trainable_params():,} "
                 f"({self.model.param_efficiency():.2f}% of total)")

    def _forward_step(self, batch: dict) -> dict:
        """Single forward pass — campiona timestep e calcola rumore."""
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        B = batch["cond_rgb"].shape[0]

        # Sample timesteps uniformi
        timesteps = torch.randint(0, 1000, (B,), device=self.device).long()

        # Aggiunge rumore al target (forward diffusion)
        noise = torch.randn_like(batch["target_rgb"].flatten(0, 1))
        alpha_t = self._get_alpha(timesteps)  # [B]
        alpha_t_v = alpha_t.view(B, 1, 1, 1, 1)

        # Flatten views per il forward pass
        target_flat = batch["target_rgb"].flatten(0, 1)   # [B*V, 4, H, W]
        noisy_target = (alpha_t_v.squeeze(-1).expand_as(
            batch["target_rgb"]).flatten(0, 1) ** 0.5 * target_flat +
            (1 - alpha_t_v.squeeze(-1).expand_as(
            batch["target_rgb"]).flatten(0, 1)) ** 0.5 * noise)

        with autocast(dtype=self._autocast_dtype):
            model_out = self.model(
                conditioning_rgb=batch["cond_rgb"],
                conditioning_dino=batch["cond_dino"],
                conditioning_c2w=batch["cond_c2w"],
                noisy_target=noisy_target.unflatten(0, (B, -1)),
                target_c2w=batch["target_c2w"],
                target_plucker=batch["target_plucker"],
                timesteps=timesteps,
            )

        return {
            "noise_pred":   model_out["noise_pred"],
            "noise_target": noise.unflatten(0, (B, -1)),
            "depth_pred":   model_out.get("depth_pred"),
        }

    def _get_alpha(self, t: torch.Tensor) -> torch.Tensor:
        """Cosine noise schedule (Nichol & Dhariwal, 2021)."""
        s = 0.008
        t_norm = t.float() / 1000
        f_t  = torch.cos((t_norm + s) / (1 + s) * math.pi / 2) ** 2
        f_0  = torch.cos(torch.tensor(s / (1 + s) * math.pi / 2)) ** 2
        return (f_t / f_0).clamp(0, 1)

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(self.train_loader):
            # Forward
            model_output = self._forward_step(batch)
            timesteps    = torch.randint(0, 1000, (batch["cond_rgb"].shape[0],),
                                          device=self.device)
            losses = self.criterion(model_output, batch, timesteps)
            loss   = losses["total"] / self.cfg.accumulation_steps

            # Backward
            if self.cfg.mixed_precision == "fp16":
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (step + 1) % self.cfg.accumulation_steps == 0:
                if self.cfg.mixed_precision == "fp16":
                    self.scaler.unscale_(self.optimizer)

                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.grad_clip)

                if self.cfg.mixed_precision == "fp16":
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                total_loss += losses["total"].item()

                # Logging
                if self.global_step % 10 == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    metrics = {
                        "train/loss_total": losses["total"].item(),
                        "train/loss_noise": losses["noise"].item(),
                        "train/grad_norm": grad_norm.item(),
                        "train/lr": lr,
                        "train/step": self.global_step,
                        "train/epoch": epoch,
                    }
                    if "depth" in losses:
                        metrics["train/loss_depth"] = losses["depth"].item()
                    self.tracker.log(metrics, step=self.global_step)

                # Checkpoint
                if self.global_step % self.cfg.save_every_n_steps == 0:
                    self._save_checkpoint()

                # Eval
                if (self.val_loader and
                        self.global_step % self.cfg.eval_every_n_steps == 0):
                    val_metrics = self.evaluate()
                    self.tracker.log(val_metrics, step=self.global_step)
                    if val_metrics["val/loss"] < self.best_val_loss:
                        self.best_val_loss = val_metrics["val/loss"]
                        self._save_checkpoint(is_best=True)

        elapsed = time.time() - t0
        n_steps = max(len(self.train_loader) // self.cfg.accumulation_steps, 1)
        return {"epoch_loss": total_loss / n_steps, "epoch_time": elapsed}

    @torch.no_grad()
    def evaluate(self) -> dict:
        self.model.eval()
        total_loss = 0.0
        n = 0

        for batch in self.val_loader:
            model_output = self._forward_step(batch)
            timesteps    = torch.randint(0, 1000, (batch["cond_rgb"].shape[0],),
                                          device=self.device)
            losses = self.criterion(model_output, batch, timesteps)
            total_loss += losses["total"].item()
            n += 1

        self.model.train()
        return {"val/loss": total_loss / max(n, 1)}

    def _save_checkpoint(self, is_best: bool = False):
        state = {
            "step": self.global_step,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.cfg.__dict__,
        }
        ckpt_path = self.ckpt_manager.save(state, self.global_step, is_best)
        self.tracker.log_model(str(ckpt_path.parent))

    def train(self):
        """Loop di training principale."""
        # Resume se esiste checkpoint
        ckpt = self.ckpt_manager.load_latest(str(self.device))
        if ckpt:
            self.model.load_state_dict(ckpt["model_state"])
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            self.global_step = ckpt["step"]
            self.best_val_loss = ckpt["best_val_loss"]
            log.info(f"Resumed from step {self.global_step}")

        # Start tracker
        hparams = {
            "lr": self.cfg.learning_rate,
            "lora_r": self.cfg.lora.r,
            "lora_alpha": self.cfg.lora.lora_alpha,
            "batch_size": self.cfg.batch_size,
            "accumulation_steps": self.cfg.accumulation_steps,
            "effective_batch": self.cfg.batch_size * self.cfg.accumulation_steps,
            "mixed_precision": self.cfg.mixed_precision,
            "n_views": self.cfg.n_views,
        }
        self.tracker.start(
            run_name=f"lora_r{self.cfg.lora.r}_lr{self.cfg.learning_rate}",
            hparams=hparams)

        log.info(f"Starting training for {self.cfg.num_epochs} epochs")

        for epoch in range(self.cfg.num_epochs):
            metrics = self.train_epoch(epoch)
            log.info(f"Epoch {epoch+1}/{self.cfg.num_epochs} — "
                     f"loss: {metrics['epoch_loss']:.4f} — "
                     f"time: {metrics['epoch_time']:.1f}s")

        self._save_checkpoint()
        self.tracker.finish()
        log.info("Training complete.")


if __name__ == "__main__":
    # Smoke test delle classi di training
    lora_cfg = LoRAConfig(r=8, lora_alpha=16)
    train_cfg = TrainingConfig(
        num_epochs=2,
        batch_size=2,
        lora=lora_cfg,
        use_wandb=False,
        use_mlflow=False,
    )

    # Test LoRALinear manuale
    linear = nn.Linear(512, 512)
    lora_linear = LoRALinear(linear, r=8, alpha=16)
    x = torch.randn(4, 512)
    out = lora_linear(x)
    assert out.shape == (4, 512), f"Expected (4,512), got {out.shape}"

    # Test DiffusionLoss
    loss_fn = DiffusionLoss()
    pred = torch.randn(2, 4, 4, 32, 32)
    tgt  = torch.randn(2, 4, 4, 32, 32)
    t    = torch.randint(0, 1000, (2,))
    result = loss_fn(
        {"noise_pred": pred, "noise_target": tgt},
        {"target_depth": torch.zeros(2, 4, 1, 32, 32)},
        t)
    assert "total" in result and "noise" in result

    # Params efficiency
    base = nn.Transformer(d_model=512, nhead=8, num_encoder_layers=4)
    wrapper = LoRAModelWrapper(base, lora_cfg)
    print(f"Param efficiency: {wrapper.param_efficiency():.2f}%")
    print("Training module OK")
