#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable path resolution and checked state-dict loading for Quillan-Ronin ONI.

Resolution priority for repository root (`get_quillan_root`):
  1. ``QUILLAN_ROOT`` environment variable (validated to be an existing directory).
  2. Relative walk-up from ``anchor`` (or this file's location) looking for the
     repository markers (``03 - Training & Model``).
  3. Clear ``FileNotFoundError`` with remediation instructions if neither succeeds.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

_ROOT_MARKER = "03 - Training & Model"
_ENV_VAR = "QUILLAN_ROOT"


def get_quillan_root(anchor: Optional[Path | str] = None) -> Path:
    """Resolve the Quillan repository root without hard-coded drive assumptions.

    Args:
        anchor: Optional file or directory path used as the starting point for
            relative parent traversal when ``QUILLAN_ROOT`` is not set.

    Returns:
        Resolved ``Path`` to the repository root directory.

    Raises:
        FileNotFoundError: If ``QUILLAN_ROOT`` points to a missing path or no
            ancestor directory contains the ``03 - Training & Model`` marker.
    """
    env_val = os.environ.get(_ENV_VAR, "").strip()
    if env_val:
        candidate = Path(env_val).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"{_ENV_VAR} is set to {env_val!r} (resolved: {candidate}), "
                "which does not exist or is not a directory. "
                f"Point {_ENV_VAR} to a valid Quillan repository root or unset it "
                "to use relative __file__ resolution."
            )
        return candidate

    start = Path(anchor).resolve() if anchor is not None else Path(__file__).resolve()
    if start.is_file():
        start = start.parent

    for parent in (start, *start.parents):
        if (parent / _ROOT_MARKER).is_dir():
            return parent

    raise FileNotFoundError(
        f"Unable to locate Quillan repository root (expected directory containing "
        f"{_ROOT_MARKER!r}) starting from {start}. "
        f"Set the {_ENV_VAR} environment variable to the repository root path."
    )


def get_training_dir(anchor: Optional[Path | str] = None) -> Path:
    """Return ``<QUILLAN_ROOT>/03 - Training & Model``."""
    return get_quillan_root(anchor) / _ROOT_MARKER


def get_scripts_dir(anchor: Optional[Path | str] = None) -> Path:
    """Return ``<QUILLAN_ROOT>/03 - Training & Model/scripts``."""
    return get_training_dir(anchor) / "scripts"


def get_exports_dir(anchor: Optional[Path | str] = None) -> Path:
    """Return ``<QUILLAN_ROOT>/exports``."""
    return get_quillan_root(anchor) / "exports"


def get_donor_cache_dir(anchor: Optional[Path | str] = None) -> Path:
    """Return ``<QUILLAN_ROOT>/exports/donor_cache_v23``."""
    return get_exports_dir(anchor) / "donor_cache_v23"


def get_tokenizer_path(anchor: Optional[Path | str] = None) -> Path:
    """Return the canonical v5.5 200,005-vocab union tokenizer path."""
    return get_exports_dir(anchor) / "quillan_tokenizer_v55_phi4union" / "tokenizer.json"


def get_canonical_oni_dir(anchor: Optional[Path | str] = None) -> Path:
    """Return ``<QUILLAN_ROOT>/09 - Projects/projects/oni``."""
    return get_quillan_root(anchor) / "09 - Projects" / "projects" / "oni"


def resolve_repo_path(
    *parts: str,
    anchor: Optional[Path | str] = None,
    must_exist: bool = False,
) -> Path:
    """Resolve a path relative to the Quillan repository root."""
    path = get_quillan_root(anchor).joinpath(*parts)
    if must_exist and not path.exists():
        raise FileNotFoundError(
            f"Required Quillan repository path does not exist: {path} "
            f"(resolved via {_ENV_VAR} or relative root)."
        )
    return path


def load_state_dict_checked(
    module: Any,
    state_dict: Mapping[str, Any],
    *,
    strict: bool = True,
    logger: Optional[logging.Logger] = None,
    context: str = "",
) -> Tuple[list[str], list[str]]:
    """Load a PyTorch state_dict with explicit missing/unexpected key reporting.

    Replaces silent ``strict=False`` loads by surfacing exact missing and
    unexpected key counts and previews. When ``strict=True``, raises
    ``RuntimeError`` if any keys are missing or unexpected.

    Returns:
        ``(missing_keys, unexpected_keys)`` as plain lists of strings.
    """
    incompatible = module.load_state_dict(state_dict, strict=False)
    missing = list(getattr(incompatible, "missing_keys", []))
    unexpected = list(getattr(incompatible, "unexpected_keys", []))

    if missing or unexpected:
        prefix = f"[{context}] " if context else ""
        parts = []
        if missing:
            preview = ", ".join(missing[:8])
            suffix = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
            parts.append(f"missing={len(missing)} [{preview}{suffix}]")
        if unexpected:
            preview = ", ".join(unexpected[:8])
            suffix = f" (+{len(unexpected) - 8} more)" if len(unexpected) > 8 else ""
            parts.append(f"unexpected={len(unexpected)} [{preview}{suffix}]")
        summary = f"{prefix}state_dict key mismatch: " + "; ".join(parts)

        if strict:
            raise RuntimeError(summary)
        if logger is not None:
            logger.warning(summary)
        else:
            warnings.warn(summary, RuntimeWarning, stacklevel=2)

    return missing, unexpected
