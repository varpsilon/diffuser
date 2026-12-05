"""trainer with ema, lr scheduling, and cool logging"""
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

try:  # optional logging backends
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None

from loss import DiffusionLoss
from sampler import Sampler, sample_with_confidence
from schedule import NoiseScheduler


class EMA:
    """exponential moving average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.999, device: str = "cuda"):
        self.decay = decay
        self.device = device
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach().to(device)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data.to(self.device), alpha=1 - self.decay)

    def apply_shadow(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name].to(param.data.device))

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])


class Trainer:
    """trainer with all the cool stuff."""

    def __init__(
        self,
        model: nn.Module,
        noise_scheduler: NoiseScheduler,
        loss_fn: DiffusionLoss,
        config,
        device: str = "cuda",
        use_amp: Optional[bool] = None,
        use_ema: Optional[bool] = None,
    ):
        self.model = model
        self.noise_scheduler = noise_scheduler.to(device)
        self.loss_fn = loss_fn
        self.config = config
        self.device = device

        self.use_amp = (config.training.amp if use_amp is None else use_amp) and device != "cpu"

        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            betas=tuple(config.optimizer.betas),
            eps=config.optimizer.eps,
        )
        self.scheduler = self._get_scheduler()

        self.use_ema = config.training.ema if use_ema is None else use_ema
        if self.use_ema:
            self.ema = EMA(model, decay=config.training.ema_decay, device=device)

        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None

        self.writer = None
        self.wandb_run = None
        self._setup_logging()

        self.step = 0
        self.epoch = 0

    def _get_scheduler(self):
        num_steps = self.config.training.num_steps
        name = self.config.training.lr_schedule
        if name == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=num_steps, eta_min=self.config.training.learning_rate * 0.01
            )
        if name == "constant":
            return optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0, total_iters=num_steps)
        return optim.lr_scheduler.PolynomialLR(self.optimizer, total_iters=num_steps, power=1.0)

    def _setup_logging(self):
        log_dir = Path(self.config.logging.checkpoint_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        if SummaryWriter is not None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.writer = SummaryWriter(str(log_dir / f"session_{stamp}"))

        if wandb is not None and os.getenv("WANDB_API_KEY"):
            wandb.init(
                project=self.config.logging.wandb_project,
                name=f"diffuser-{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    "model": vars(self.config.model),
                    "training": vars(self.config.training),
                },
            )
            self.wandb_run = wandb.run

    def _batch_labels(self, batch, dropout: bool = False):
        """class labels for the batch, or None for unconditional models."""
        if getattr(self.model, "num_classes", 0) <= 0:
            return None
        meta = batch[1]
        labels = meta["label"] if isinstance(meta, dict) else meta
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        if dropout and self.config.training.label_dropout > 0:
            null = torch.full_like(labels, self.model.num_classes)
            mask = torch.rand_like(labels.float()) < self.config.training.label_dropout
            labels = torch.where(mask, null, labels)
        return labels

    def train_step(self, batch) -> Dict[str, float]:
        """single training step over a batch."""
        x0 = batch[0].to(self.device)
        b = x0.shape[0]
        y = self._batch_labels(batch, dropout=True)

        t = torch.randint(0, self.config.training.num_timesteps, (b,), device=self.device)
        noise = torch.randn_like(x0)
        x_t = self.noise_scheduler.q_sample(x0, t, noise)

        self.optimizer.zero_grad(set_to_none=True)

        if self.use_amp:
            with torch.cuda.amp.autocast():
                out = self.model(x_t, t, y=y)
                loss, metrics = self.loss_fn(out, noise, x0, x_t, t, self.noise_scheduler)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            out = self.model(x_t, t, y=y)
            loss, metrics = self.loss_fn(out, noise, x0, x_t, t, self.noise_scheduler)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
            self.optimizer.step()

        if self.use_ema:
            self.ema.update(self.model)

        self.scheduler.step()
        self.step += 1
        return metrics

    def log_metrics(self, metrics: dict, prefix: str = "train"):
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(f"{prefix}/{key}", value, self.step)
        if self.wandb_run:
            wandb.log({f"{prefix}/{k}": v for k, v in metrics.items()}, step=self.step)

    @torch.no_grad()
    def validate(self, val_loader, max_batches: int = 10) -> Dict[str, float]:
        self.model.eval()
        total = 0.0
        count = 0
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            x0 = batch[0].to(self.device)
            y = self._batch_labels(batch)
            t = torch.randint(0, self.config.training.num_timesteps, (x0.shape[0],), device=self.device)
            noise = torch.randn_like(x0)
            x_t = self.noise_scheduler.q_sample(x0, t, noise)
            out = self.model(x_t, t, y=y)
            _, metrics = self.loss_fn(out, noise, x0, x_t, t, self.noise_scheduler)
            total += metrics["mse"]
            count += 1
        self.model.train()
        return {"val_loss": total / max(count, 1)}

    @torch.no_grad()
    def sample(
        self,
        n: int = 16,
        use_ema: Optional[bool] = None,
        class_ids=None,
        guidance_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """generate n images, using EMA weights and class guidance when available."""
        use_ema = self.use_ema if use_ema is None else use_ema
        self.model.eval()
        if use_ema and getattr(self, "ema", None) is not None:
            self.ema.apply_shadow(self.model)

        sampler = Sampler(
            self.noise_scheduler,
            num_steps=self.config.sampling.num_steps,
            sampler_type=self.config.sampling.sampler_type,
            eta=self.config.sampling.eta,
        )
        size = self.config.model.image_size

        y = None
        y_null = None
        gs = 1.0
        if getattr(self.model, "num_classes", 0) > 0:
            if class_ids is None:
                class_ids = torch.arange(n) % self.model.num_classes
            y = torch.as_tensor(class_ids, device=self.device, dtype=torch.long)[:n]
            if y.numel() < n:
                y = y.repeat((n + y.numel() - 1) // y.numel())[:n]
            y_null = torch.full_like(y, self.model.num_classes)
            gs = self.config.sampling.guidance_scale if guidance_scale is None else guidance_scale

        samples = sampler.sample(
            self.model,
            (n, self.config.model.channels, size, size),
            y=y,
            guidance_scale=gs,
            y_null=y_null,
            progress=False,
        )

        if use_ema and getattr(self, "ema", None) is not None:
            self.ema.restore(self.model)

        self.model.train()
        return samples

    def save_checkpoint(self, name: Optional[str] = None):
        save_dir = Path(self.config.logging.checkpoint_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        name = name or f"step_{self.step}"

        ckpt = {
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": {
                "model": vars(self.config.model),
                "training": vars(self.config.training),
            },
        }
        if self.use_ema:
            ckpt["ema_state_dict"] = self.ema.shadow

        path = save_dir / f"{name}.pt"
        torch.save(ckpt, path)
        torch.save(ckpt, save_dir / "latest.pt")

        # keep only the most recent N step checkpoints to bound disk usage
        keep_last = getattr(self.config.logging, "keep_last", 3)
        if keep_last and keep_last > 0:
            step_ckpts = sorted(
                save_dir.glob("step_*.pt"),
                key=lambda p: int(p.stem.split("_")[-1]),
            )
            for old in step_ckpts[:-keep_last]:
                old.unlink(missing_ok=True)

        return path

    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt.get("ema_state_dict", ckpt["model_state_dict"])
        self.model.load_state_dict(state)
        if load_optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.step = ckpt.get("step", 0)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_steps: Optional[int] = None,
        sample_every: Optional[int] = None,
        n_samples: int = 4,
    ):
        """main training loop; iterates the loader until num_steps is reached."""
        from tqdm import tqdm
        from utils import save_image_grid

        num_steps = num_steps or self.config.training.num_steps
        cfg = self.config.logging

        self.model.train()
        eta = getattr(cfg, "sample_every", 5000)
        pbar = tqdm(
            total=num_steps,
            initial=self.step,
            desc="🚀 training",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        )

        while self.step < num_steps:
            for batch in train_loader:
                metrics = self.train_step(batch)

                if self.step % cfg.log_every == 0:
                    self.log_metrics(metrics)
                    lr = self.scheduler.get_last_lr()[0]
                    prog = self.step / num_steps * 100
                    pbar.set_postfix({
                        'loss': f"{metrics['mse']:.4f}",
                        'lr': f"{lr:.2e}",
                        'progress': f'{prog:.0f}%'
                    })

                if val_loader is not None and self.step % cfg.val_every == 0:
                    self.log_metrics(self.validate(val_loader), prefix="val")

                if self.step > 0 and self.step % cfg.save_every == 0:
                    path = self.save_checkpoint()
                    tqdm.write(f"checkpoint saved: {path}")

                if sample_every and self.step > 0 and self.step % sample_every == 0:
                    samples = self.sample(n_samples)
                    out = save_image_grid(
                        samples,
                        Path(self.config.logging.output_dir) / f"samples_step_{self.step}.png",
                        nrow=max(1, n_samples // 2),
                    )
                    tqdm.write(f"sample grid saved: {out}")

                pbar.update(1)
                if self.step >= num_steps:
                    break

        pbar.close()
        return self

    def close(self):
        if self.writer is not None:
            self.writer.close()
        if self.wandb_run:
            wandb.finish()
