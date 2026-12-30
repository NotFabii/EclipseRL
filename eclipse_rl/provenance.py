"""Transparent provenance metadata attached to EclipseRL checkpoints and exports."""
from __future__ import annotations

PROVENANCE_FRAMEWORK = "EclipseRL"
PROVENANCE_REPOSITORY = "https://github.com/NotFabii/EclipseRL"
PROVENANCE_LICENSE = "PolyForm-Noncommercial-1.0.0"
PROVENANCE_NOTICE = (
    "Required Notice: Trained or exported with EclipseRL by Fabian (NotFabii) "
    "(https://github.com/NotFabii/EclipseRL). Noncommercial use only under "
    "PolyForm-Noncommercial-1.0.0 unless separately licensed."
)


def checkpoint_provenance(stage: str = "ppo", version: str | None = None) -> dict[str, str]:
    """Return plain-dict provenance metadata (PyTorch ``weights_only=True`` safe)."""
    if version is None:
        try:
            from eclipse_rl import __version__ as pkg_version
            version = str(pkg_version)
        except Exception:
            version = "3.1.0"
    return {
        "framework": PROVENANCE_FRAMEWORK,
        "version": str(version),
        "repository": PROVENANCE_REPOSITORY,
        "license": PROVENANCE_LICENSE,
        "stage": str(stage),
        "notice": PROVENANCE_NOTICE,
    }
