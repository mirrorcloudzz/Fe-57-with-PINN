"""Crash-safe periodic checkpointing and seamless resume utilities for Fe-57-with-PINN.

Designed for long GPU/CPU training runs on unstable machines:
  - Atomic writes (write to *.tmp -> flush + os.fsync -> os.replace) so a sudden crash,
    power loss, or reboot never leaves a truncated/corrupted checkpoint.
  - Rolling backup (checkpoint_latest.pt + checkpoint_backup.pt + checkpoint_best.pt)
    with automatic fallback to checkpoint_backup.pt if the latest file is unreadable.
  - Dual periodic trigger: save every N steps OR every T wall-clock seconds (default 120 s).
  - Human-readable run_status.json updated atomically on every checkpoint.
  - Graceful SIGINT/SIGTERM/SIGBREAK interrupt handler to save immediately before exit.
  - Full RNG + optimizer + scheduler state capture for seamless resume.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write a JSON file with flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(payload: Dict[str, Any], path: Path, keep_backup_path: Optional[Path] = None) -> None:
    """Atomically save a PyTorch checkpoint with flush + fsync + os.replace.

    If `keep_backup_path` is provided and `path` already exists, `path` is first
    copied atomically to `keep_backup_path` before replacing `path`, ensuring at least
    one intact checkpoint is always present on disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if keep_backup_path is not None and path.is_file():
        bak_tmp = keep_backup_path.with_suffix(keep_backup_path.suffix + ".tmp")
        try:
            shutil.copy2(path, bak_tmp)
            os.replace(bak_tmp, keep_backup_path)
        except OSError:
            if bak_tmp.exists():
                try:
                    bak_tmp.unlink()
                except OSError:
                    pass

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states for reproducible resume."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: Optional[Dict[str, Any]]) -> None:
    """Restore captured RNG states (best-effort across CPU/CUDA device changes)."""
    if not rng_state:
        return
    try:
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch_cpu" in rng_state:
            cpu_s = rng_state["torch_cpu"]
            if isinstance(cpu_s, torch.Tensor):
                torch.set_rng_state(cpu_s.cpu().to(torch.uint8))
        if "torch_cuda" in rng_state and torch.cuda.is_available():
            cuda_states = rng_state["torch_cuda"]
            if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_states])
    except Exception as exc:
        print(f"[Checkpointer] Warning: could not fully restore RNG state ({exc}); continuing.", flush=True)


def resolve_and_load_checkpoint(
    resume_arg: Optional[str],
    out_dir: Path,
    map_location: str | torch.device = "cpu",
) -> Optional[Dict[str, Any]]:
    """Resolve `--resume` argument and safely load a checkpoint.

    Supported `resume_arg` values:
      - None / "" : return None (start fresh)
      - "auto"    : load `out_dir/checkpoint_latest.pt` (fallback `checkpoint_backup.pt`),
                    or return None cleanly if no checkpoint exists yet.
      - "latest"  : same as "auto", but raises FileNotFoundError if none exist.
      - <path>    : load explicit checkpoint file path.
    """
    if not resume_arg:
        return None

    mode = str(resume_arg).strip()
    if mode.lower() in ("auto", "latest"):
        candidates = [
            out_dir / "checkpoint_latest.pt",
            out_dir / "checkpoint_backup.pt",
        ]
        last_err: Optional[Exception] = None
        for cand in candidates:
            if cand.is_file():
                try:
                    ckpt = torch.load(cand, map_location=map_location, weights_only=False)
                    print(f"[Resume] Loaded checkpoint from {cand}", flush=True)
                    return ckpt
                except Exception as exc:
                    last_err = exc
                    print(f"[Resume] Warning: failed to load {cand} ({exc}); trying backup...", flush=True)
        if mode.lower() == "auto":
            print(f"[Resume] No existing checkpoint in {out_dir}; starting fresh run.", flush=True)
            return None
        if last_err is not None:
            raise RuntimeError(f"All checkpoint candidates in {out_dir} failed to load: {last_err}") from last_err
        raise FileNotFoundError(f"No checkpoint_latest.pt or checkpoint_backup.pt found in {out_dir}")

    explicit = Path(mode)
    if not explicit.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {explicit}")
    ckpt = torch.load(explicit, map_location=map_location, weights_only=False)
    print(f"[Resume] Loaded checkpoint from {explicit}", flush=True)
    return ckpt


class InterruptGuard:
    """Context manager catching SIGINT/SIGTERM/SIGBREAK to request a graceful checkpoint save."""

    def __init__(self) -> None:
        self.interrupted: bool = False
        self.signal_name: Optional[str] = None
        self._old_handlers: Dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = str(signum)
        self.interrupted = True
        self.signal_name = name
        print(
            f"\n[InterruptGuard] Received {name} — finishing current step to save crash-safe checkpoint...",
            flush=True,
        )

    def __enter__(self) -> "InterruptGuard":
        sigs = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):
            sigs.append(signal.SIGBREAK)
        for s in sigs:
            try:
                self._old_handlers[s] = signal.getsignal(s)
                signal.signal(s, self._handle)
            except (ValueError, OSError):
                pass
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        for s, old in self._old_handlers.items():
            try:
                signal.signal(s, old)
            except (ValueError, OSError):
                pass


class PeriodicCheckpointer:
    """Manages periodic (step & wall-time) atomic checkpoints, best tracking, and status JSON."""

    def __init__(
        self,
        out_dir: Path,
        save_every_steps: int = 50,
        save_every_sec: float = 120.0,
        resume_cmd: str = "",
        initial_best_loss: float = float("inf"),
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_steps = max(1, int(save_every_steps))
        self.save_every_sec = max(5.0, float(save_every_sec))
        self.resume_cmd = resume_cmd
        self.best_loss = float(initial_best_loss)
        self._last_save_mono = time.monotonic()

        self.latest_path = self.out_dir / "checkpoint_latest.pt"
        self.backup_path = self.out_dir / "checkpoint_backup.pt"
        self.best_path = self.out_dir / "checkpoint_best.pt"
        self.status_path = self.out_dir / "run_status.json"

    def should_save(self, step_in_stage: int, force: bool = False) -> bool:
        if force:
            return True
        if step_in_stage > 0 and (step_in_stage % self.save_every_steps == 0):
            return True
        if (time.monotonic() - self._last_save_mono) >= self.save_every_sec:
            return True
        return False

    def save(
        self,
        payload: Dict[str, Any],
        metric_loss: float,
        status: str,
        stage: str,
        adam_step: int,
        adam_total: int,
        lbfgs_iter: int,
        lbfgs_total: int,
        elapsed_wall_s: float,
        quiet: bool = False,
    ) -> bool:
        """Atomically save latest checkpoint (+ rolling backup + best checkpoint + status JSON).
        Returns True if `metric_loss` set a new best.
        """
        is_best = np.isfinite(metric_loss) and (metric_loss < self.best_loss)
        if is_best:
            self.best_loss = float(metric_loss)

        enriched = dict(payload)
        enriched.update(
            {
                "format_version": 1,
                "status": status,
                "stage": stage,
                "adam_step": int(adam_step),
                "adam_total": int(adam_total),
                "lbfgs_iter": int(lbfgs_iter),
                "lbfgs_total": int(lbfgs_total),
                "best_loss": float(self.best_loss),
                "latest_loss": float(metric_loss),
                "wall_seconds": float(elapsed_wall_s),
                "saved_utc": _utc_now_iso(),
                "rng_state": capture_rng_state(),
            }
        )

        atomic_torch_save(enriched, self.latest_path, keep_backup_path=self.backup_path)
        if is_best:
            atomic_torch_save(enriched, self.best_path, keep_backup_path=None)

        status_doc = {
            "status": status,
            "stage": stage,
            "adam_step": int(adam_step),
            "adam_total": int(adam_total),
            "lbfgs_iter": int(lbfgs_iter),
            "lbfgs_total": int(lbfgs_total),
            "latest_loss": float(metric_loss),
            "best_loss": float(self.best_loss),
            "elapsed_wall_seconds": round(float(elapsed_wall_s), 2),
            "last_saved_utc": enriched["saved_utc"],
            "latest_checkpoint": str(self.latest_path),
            "best_checkpoint": str(self.best_path),
            "resume_command": self.resume_cmd,
        }
        atomic_write_json(self.status_path, status_doc)
        self._last_save_mono = time.monotonic()

        if not quiet:
            tag = " [NEW BEST]" if is_best else ""
            print(
                f"  [Checkpoint saved] status={status} stage={stage} "
                f"adam={adam_step}/{adam_total} lbfgs={lbfgs_iter}/{lbfgs_total} "
                f"loss={metric_loss:.4e}{tag} -> {self.latest_path.name}",
                flush=True,
            )
        return is_best
