"""Fe-57 with PINN: Physics-Constrained Hybrid UDE & Causal-PINN for Resonant Fe-57 Nuclear Quantum Optics."""

import os
import sys
from pathlib import Path


def _ensure_windows_conda_dlls() -> None:
    """Ensure conda Library/bin DLLs (BLAS/LAPACK) are discoverable on Windows."""
    if os.name == "nt":
        conda_bin = Path(sys.prefix) / "Library" / "bin"
        if conda_bin.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(conda_bin))
            if str(conda_bin) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(conda_bin) + os.pathsep + os.environ.get("PATH", "")


_ensure_windows_conda_dlls()

__all__ = ["constants", "metrics", "physics_numpy"]
