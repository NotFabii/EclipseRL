"""Automated stat-driven curriculum engine for EclipseRL v3.2.

Provides:
  - ``StageCondition``: metric threshold comparator with consecutive-check hysteresis/patience
    and composable ``all_of`` / ``any_of`` logic so noisy metric spikes never prematurely
    advance training stages.
  - ``CurriculumStage``: stage specification with reward weights (plain dict, ``RewardWeights``,
    or Studio reward recipe dict / JSON path), state-setter weights (plain dict or Studio state
    recipe dict / JSON path), hyperparameter overrides, advancement conditions, ``min_steps``,
    and smooth ``linear`` / ``cosine`` transition blending over ``blend_steps``.
  - ``CurriculumScheduler``: stateful curriculum controller with ``.step(metrics)``, in-place
    ``.apply_to_reward(reward_fn)`` (``ConfigurableReward``, ``RewardWeights``, ``CombinedReward``,
    ``DefaultReward``, and mode/custom rewards), ``.build_starts()``, JSON serialization
    (``to_json`` / ``from_json``), checkpoint persistence (``state_dict`` / ``load_state_dict``),
    and Web UI status snapshots (``status_dict``).
  - ``make_default_curriculum()``: built-in 3-stage Rocket League curriculum
    (Ball Contact & Speed -> Shooting, Kickoffs & Aerials -> Full Sparse Competitive).
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fused_v3 import ConfigurableReward, REWARD_TERM_NAMES, RewardWeights

VALID_OPS: tuple[str, ...] = (">=", ">", "<=", "<", "==", "!=")
VALID_BLEND_MODES: tuple[str, ...] = ("linear", "cosine")
VALID_ADVANCE_MODES: tuple[str, ...] = ("all", "any")

# Canonical metric key aliases for seamless interop with LiveBridge / PPO / Eval logs
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "steps": ("step", "total_steps"),
    "step": ("steps", "total_steps"),
    "explained_variance": ("ev",),
    "ev": ("explained_variance",),
    "approx_kl": ("kl",),
    "kl": ("approx_kl",),
}

_REWARD_WEIGHT_FIELDS: frozenset[str] = frozenset(REWARD_TERM_NAMES) | frozenset(("team_spirit", "zero_sum"))


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        f = float(val)
        return math.isfinite(f)
    except (TypeError, ValueError):
        return False


def _sanitize_json(val: Any) -> Any:
    """Recursively convert values into clean JSON-safe primitives with no NaN/Inf."""
    if hasattr(val, "item") and callable(val.item):
        try:
            val = val.item()
        except Exception:
            pass
    if isinstance(val, bool) or val is None or isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else 0.0
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json(v) for v in val]
    return str(val)


def _compare(value: float, op: str, threshold: float) -> bool:
    if op == ">=":
        return value >= threshold
    if op == ">":
        return value > threshold
    if op == "<=":
        return value <= threshold
    if op == "<":
        return value < threshold
    if op == "==":
        return math.isclose(value, threshold, rel_tol=1e-9, abs_tol=1e-9)
    if op == "!=":
        return not math.isclose(value, threshold, rel_tol=1e-9, abs_tol=1e-9)
    raise ValueError(f"Unsupported comparison operator {op!r}; expected one of {VALID_OPS}")


def _lookup_metric(metrics: dict[str, Any], name: str) -> float | None:
    """Look up a numeric metric value (with common alias fallback), returning None if absent or non-finite."""
    if not isinstance(metrics, dict):
        return None
    candidates = (name,) + _METRIC_ALIASES.get(name, ())
    for key in candidates:
        if key in metrics and metrics[key] is not None:
            raw = metrics[key]
            if hasattr(raw, "item") and callable(raw.item):
                try:
                    raw = raw.item()
                except Exception:
                    pass
            if _is_finite_number(raw):
                return float(raw)
            return None
    return None


def _ease_alpha(alpha: float, mode: str) -> float:
    a = max(0.0, min(1.0, float(alpha)))
    if mode == "linear":
        return a
    if mode == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * a))
    raise ValueError(f"Unsupported blend_mode {mode!r}; expected one of {VALID_BLEND_MODES}")


def _blend_dicts(
    from_weights: dict[str, float],
    to_weights: dict[str, float],
    weight: float,
) -> dict[str, float]:
    """Interpolate two weight dicts over their key union (missing keys default to 0.0)."""
    w = max(0.0, min(1.0, float(weight)))
    inv = 1.0 - w
    out: dict[str, float] = {}
    # Preserve deterministic key ordering: keys from target first, then any keys only in previous
    seen: set[str] = set()
    for k in to_weights:
        seen.add(k)
        out[k] = float(from_weights.get(k, 0.0)) * inv + float(to_weights[k]) * w
    for k in from_weights:
        if k not in seen:
            out[k] = float(from_weights[k]) * inv
    return out


def _unwrap_recipe_dict(payload: dict[str, Any]) -> dict[str, Any]:
    if "recipe" in payload and isinstance(payload["recipe"], dict):
        return payload["recipe"]
    return payload


def _is_studio_recipe_dict(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    inner = _unwrap_recipe_dict(obj)
    return isinstance(inner.get("components"), list)


def extract_reward_weights_from_recipe(recipe: dict[str, Any] | str | Path) -> dict[str, float]:
    """Extract a flat ``dict[str, float]`` of reward weights from a Studio reward recipe or JSON path.

    Handles both exported Studio recipe wrappers (``{"schema": "eclipse_rl.reward_recipe.v1", "recipe": {...}}``)
    and raw recipe dicts (``{"components": [...]}``), as well as plain weight dicts.
    """
    if isinstance(recipe, (str, Path)):
        path = Path(recipe)
        if not path.is_file():
            raise FileNotFoundError(f"Reward recipe JSON not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Reward recipe JSON must contain an object: {path}")
        return extract_reward_weights_from_recipe(raw)

    if isinstance(recipe, RewardWeights):
        return recipe.to_dict()

    if not isinstance(recipe, dict):
        raise TypeError(f"Expected dict, RewardWeights, or JSON path; got {type(recipe).__name__}")

    if not _is_studio_recipe_dict(recipe):
        # Plain dict of {term: weight}
        out: dict[str, float] = {}
        for k, v in recipe.items():
            if not _is_finite_number(v):
                raise ValueError(f"Reward weight for {k!r} must be a finite number, got {v!r}")
            out[str(k)] = float(v)
        return out

    inner = _unwrap_recipe_dict(recipe)
    comps = inner.get("components", [])
    weights: dict[str, float] = {}
    enabled_ids: set[str] = set()
    ts_values: list[float] = []
    zs_values: list[float] = []

    for comp in comps:
        if not isinstance(comp, dict):
            continue
        cid = str(comp.get("id") or "").strip().lower()
        if not cid:
            continue
        enabled = bool(comp.get("enabled", True))
        if not enabled:
            if cid not in enabled_ids:
                weights.setdefault(cid, 0.0)
            continue

        raw_w = comp.get("weight", 0.0)
        if not _is_finite_number(raw_w):
            raise ValueError(f"Reward component {cid!r} has non-finite weight {raw_w!r}")
        fw = float(raw_w)
        if cid in enabled_ids:
            weights[cid] = weights.get(cid, 0.0) + fw
        else:
            weights[cid] = fw
            enabled_ids.add(cid)

        params = comp.get("params")
        if isinstance(params, dict) and cid in REWARD_TERM_NAMES:
            if "team_spirit" in params and _is_finite_number(params["team_spirit"]):
                ts_values.append(float(params["team_spirit"]))
            if "zero_sum" in params and _is_finite_number(params["zero_sum"]):
                zs_values.append(float(params["zero_sum"]))

    # Propagate non-zero team_spirit / zero_sum if specified in Studio recipe params
    non_zero_ts = [v for v in ts_values if v != 0.0]
    if non_zero_ts and "team_spirit" not in weights:
        weights["team_spirit"] = max(0.0, min(1.0, sum(non_zero_ts) / len(non_zero_ts)))
    non_zero_zs = [v for v in zs_values if v != 0.0]
    if non_zero_zs and "zero_sum" not in weights:
        weights["zero_sum"] = max(0.0, min(1.0, sum(non_zero_zs) / len(non_zero_zs)))

    return weights


def extract_state_weights_from_recipe(
    recipe: dict[str, Any] | str | Path,
    *,
    normalize_studio: bool = True,
) -> dict[str, float]:
    """Extract a ``dict[str, float]`` of state-setter weights from a Studio state recipe or JSON path."""
    if isinstance(recipe, (str, Path)):
        path = Path(recipe)
        if not path.is_file():
            raise FileNotFoundError(f"State recipe JSON not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"State recipe JSON must contain an object: {path}")
        return extract_state_weights_from_recipe(raw, normalize_studio=normalize_studio)

    if not isinstance(recipe, dict):
        raise TypeError(f"Expected dict or JSON path for state_weights; got {type(recipe).__name__}")

    if not _is_studio_recipe_dict(recipe):
        out: dict[str, float] = {}
        for k, v in recipe.items():
            if not _is_finite_number(v):
                raise ValueError(f"State weight for {k!r} must be a finite number, got {v!r}")
            fv = float(v)
            if fv < 0.0:
                raise ValueError(f"State weight for {k!r} must be >= 0, got {fv}")
            out[str(k)] = fv
        return out

    inner = _unwrap_recipe_dict(recipe)
    comps = inner.get("components", [])
    weights: dict[str, float] = {}
    for comp in comps:
        if not isinstance(comp, dict):
            continue
        cid = str(comp.get("id") or "").strip().lower()
        if not cid:
            continue
        if not bool(comp.get("enabled", True)):
            weights.setdefault(cid, 0.0)
            continue
        raw_w = comp.get("weight", 0.0)
        if not _is_finite_number(raw_w):
            raise ValueError(f"State component {cid!r} has non-finite weight {raw_w!r}")
        fw = max(0.0, float(raw_w))
        weights[cid] = weights.get(cid, 0.0) + fw

    if normalize_studio:
        total = sum(v for v in weights.values() if v > 0.0)
        if total > 0.0:
            weights = {k: v / total for k, v in weights.items()}
    return weights


# --------------------------------------------------------------------------- StageCondition
@dataclass
class StageCondition:
    """Metric threshold condition with consecutive-check patience/hysteresis and logical composition.

    Examples:
        Leaf condition (must hold for 3 consecutive evaluations)::

            StageCondition(metric="touch_rate", op=">=", threshold=0.3, patience=3)

        Composite ``all_of`` / ``any_of`` conditions::

            StageCondition(all_of=[
                StageCondition("touch_rate", ">=", 0.25, patience=3),
                StageCondition("explained_variance", ">=", 0.5, patience=3),
            ])
            StageCondition(any_of=[
                StageCondition("eval_win_rate", ">=", 0.6, patience=3),
                StageCondition("elo", ">=", 1300.0, patience=3),
            ])
    """

    metric: str = ""
    op: str = ">="
    threshold: float = 0.0
    patience: int | None = None
    all_of: list["StageCondition"] | None = None
    any_of: list["StageCondition"] | None = None

    # Runtime hysteresis state (excluded from constructor)
    _streak: int = field(default=0, init=False, repr=False, compare=False)
    _last_value: float | None = field(default=None, init=False, repr=False, compare=False)
    _last_met: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.all_of is not None and self.any_of is not None:
            raise ValueError("StageCondition cannot specify both 'all_of' and 'any_of'")

        if self.all_of is not None:
            self.all_of = [self._coerce(c) for c in self.all_of]
            if not self.all_of:
                raise ValueError("'all_of' condition list must not be empty")
        if self.any_of is not None:
            self.any_of = [self._coerce(c) for c in self.any_of]
            if not self.any_of:
                raise ValueError("'any_of' condition list must not be empty")

        is_composite = self.all_of is not None or self.any_of is not None
        if is_composite and str(self.metric).strip():
            raise ValueError("Composite StageCondition ('all_of'/'any_of') cannot also set 'metric'")
        if self.patience is None:
            self.patience = 1 if is_composite else 3
        else:
            self.patience = int(self.patience)
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")

        if not is_composite:
            self.metric = str(self.metric).strip()
            if not self.metric:
                raise ValueError("Leaf StageCondition requires a non-empty 'metric' name")
            if self.op not in VALID_OPS:
                raise ValueError(f"Unsupported op {self.op!r}; expected one of {VALID_OPS}")
            if not _is_finite_number(self.threshold):
                raise ValueError(f"threshold must be a finite number, got {self.threshold!r}")
            self.threshold = float(self.threshold)

    @staticmethod
    def _coerce(item: "StageCondition | dict[str, Any]") -> "StageCondition":
        if isinstance(item, StageCondition):
            return item
        if isinstance(item, dict):
            return StageCondition.from_dict(item)
        raise TypeError(f"Expected StageCondition or dict, got {type(item).__name__}")

    @classmethod
    def all(cls, conditions: list["StageCondition | dict[str, Any]"], *, patience: int = 1) -> "StageCondition":
        """Convenience factory for an ``all_of`` composite condition."""
        return cls(all_of=[cls._coerce(c) for c in conditions], patience=patience)

    @classmethod
    def any(cls, conditions: list["StageCondition | dict[str, Any]"], *, patience: int = 1) -> "StageCondition":
        """Convenience factory for an ``any_of`` composite condition."""
        return cls(any_of=[cls._coerce(c) for c in conditions], patience=patience)

    @property
    def is_composite(self) -> bool:
        return self.all_of is not None or self.any_of is not None

    @property
    def streak(self) -> int:
        return self._streak

    @property
    def last_value(self) -> float | None:
        return self._last_value

    @property
    def last_met(self) -> bool:
        return self._last_met

    @property
    def is_satisfied(self) -> bool:
        assert self.patience is not None
        return self._streak >= self.patience

    def reset(self) -> None:
        """Reset hysteresis streak and cached evaluation state recursively."""
        self._streak = 0
        self._last_value = None
        self._last_met = False
        if self.all_of is not None:
            for c in self.all_of:
                c.reset()
        if self.any_of is not None:
            for c in self.any_of:
                c.reset()

    def evaluate(self, metrics: dict[str, Any]) -> bool:
        """Evaluate metrics once, updating the consecutive-hit patience streak.

        Returns True iff this condition has been met for at least ``patience`` consecutive calls.
        """
        if self.all_of is not None:
            # Evaluate every child without short-circuiting so all streaks stay up to date
            child_ok = [c.evaluate(metrics) for c in self.all_of]
            met = all(child_ok)
            self._last_value = None
        elif self.any_of is not None:
            child_ok = [c.evaluate(metrics) for c in self.any_of]
            met = any(child_ok)
            self._last_value = None
        else:
            val = _lookup_metric(metrics, self.metric)
            self._last_value = val
            met = False if val is None else _compare(val, self.op, self.threshold)

        self._last_met = met
        if met:
            self._streak += 1
        else:
            self._streak = 0
        return self.is_satisfied

    def check(self, metrics: dict[str, Any]) -> bool:
        """Alias for :meth:`evaluate`."""
        return self.evaluate(metrics)

    def to_dict(self) -> dict[str, Any]:
        if self.all_of is not None:
            return {
                "all_of": [c.to_dict() for c in self.all_of],
                "patience": int(self.patience or 1),
            }
        if self.any_of is not None:
            return {
                "any_of": [c.to_dict() for c in self.any_of],
                "patience": int(self.patience or 1),
            }
        return {
            "metric": self.metric,
            "op": self.op,
            "threshold": float(self.threshold),
            "patience": int(self.patience or 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StageCondition":
        if not isinstance(data, dict):
            raise ValueError("StageCondition config must be a dict")
        if "all_of" in data and data["all_of"] is not None:
            return cls(
                all_of=[cls._coerce(c) for c in data["all_of"]],
                patience=data.get("patience", 1),
            )
        if "any_of" in data and data["any_of"] is not None:
            return cls(
                any_of=[cls._coerce(c) for c in data["any_of"]],
                patience=data.get("patience", 1),
            )
        return cls(
            metric=str(data.get("metric", "")),
            op=str(data.get("op", ">=")),
            threshold=float(data.get("threshold", 0.0)),
            patience=data.get("patience", 3),
        )

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "streak": int(self._streak),
            "last_value": self._last_value,
            "last_met": bool(self._last_met),
        }
        if self.all_of is not None:
            out["all_of"] = [c.state_dict() for c in self.all_of]
        elif self.any_of is not None:
            out["any_of"] = [c.state_dict() for c in self.any_of]
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self._streak = max(0, int(state.get("streak", 0)))
        lv = state.get("last_value")
        self._last_value = float(lv) if _is_finite_number(lv) else None
        self._last_met = bool(state.get("last_met", False))
        if self.all_of is not None and isinstance(state.get("all_of"), list):
            for c, cs in zip(self.all_of, state["all_of"]):
                c.load_state_dict(cs)
        elif self.any_of is not None and isinstance(state.get("any_of"), list):
            for c, cs in zip(self.any_of, state["any_of"]):
                c.load_state_dict(cs)

    def status_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "patience": int(self.patience or 1),
            "streak": int(self._streak),
            "last_met": bool(self._last_met),
            "satisfied": bool(self.is_satisfied),
        }
        if self.all_of is not None:
            base["type"] = "all_of"
            base["all_of"] = [c.status_dict() for c in self.all_of]
        elif self.any_of is not None:
            base["type"] = "any_of"
            base["any_of"] = [c.status_dict() for c in self.any_of]
        else:
            base["type"] = "metric"
            base["metric"] = self.metric
            base["op"] = self.op
            base["threshold"] = float(self.threshold)
            base["last_value"] = self._last_value
        return _sanitize_json(base)


# --------------------------------------------------------------------------- CurriculumStage
@dataclass
class CurriculumStage:
    """Single stage in an EclipseRL training curriculum.

    ``reward_weights`` accepts:
      - a plain ``dict[str, float]`` (compatible with ``RewardWeights`` and ``CombinedReward``)
      - a ``RewardWeights`` instance
      - a Studio reward recipe dict (raw or ``eclipse_rl.reward_recipe.v1`` wrapper)
      - a path (``str`` or ``Path``) to a Studio reward recipe or weights JSON file

    ``state_weights`` accepts:
      - a plain ``dict[str, float]`` of state-setter weights (e.g. ``{"kickoff": 0.5, "air": 0.5}``)
      - a Studio state recipe dict (raw or ``eclipse_rl.state_recipe.v1`` wrapper)
      - a path (``str`` or ``Path``) to a Studio state recipe JSON file
    """

    name: str
    description: str = ""
    reward_weights: dict[str, float] | RewardWeights | str | Path = field(default_factory=dict)
    state_weights: dict[str, float] | str | Path = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)
    advance_on: list[StageCondition] = field(default_factory=list)
    min_steps: int = 0
    blend_steps: int = 0
    blend_mode: str = "linear"
    advance_mode: str = "all"

    # Optional preserved Studio recipe metadata (not required for weight interpolation)
    reward_recipe: dict[str, Any] | None = field(default=None, repr=False)
    state_recipe: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("CurriculumStage requires a non-empty 'name'")
        self.description = str(self.description or "").strip()

        # Resolve reward_weights (plain dict, RewardWeights, Studio recipe dict, or JSON path)
        raw_rw = self.reward_weights
        if isinstance(raw_rw, (str, Path)):
            p = Path(raw_rw)
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if _is_studio_recipe_dict(loaded):
                self.reward_recipe = copy.deepcopy(_unwrap_recipe_dict(loaded))
            self.reward_weights = extract_reward_weights_from_recipe(loaded)
        elif isinstance(raw_rw, RewardWeights):
            self.reward_weights = raw_rw.to_dict()
        elif isinstance(raw_rw, dict):
            if _is_studio_recipe_dict(raw_rw):
                self.reward_recipe = copy.deepcopy(_unwrap_recipe_dict(raw_rw))
            self.reward_weights = extract_reward_weights_from_recipe(raw_rw)
        else:
            raise TypeError(
                f"reward_weights must be dict, RewardWeights, or JSON path; got {type(raw_rw).__name__}"
            )

        # Resolve state_weights (plain dict, Studio state recipe dict, or JSON path)
        raw_sw = self.state_weights
        if isinstance(raw_sw, (str, Path)):
            p = Path(raw_sw)
            loaded_s = json.loads(p.read_text(encoding="utf-8"))
            if _is_studio_recipe_dict(loaded_s):
                self.state_recipe = copy.deepcopy(_unwrap_recipe_dict(loaded_s))
            self.state_weights = extract_state_weights_from_recipe(loaded_s)
        elif isinstance(raw_sw, dict):
            if _is_studio_recipe_dict(raw_sw):
                self.state_recipe = copy.deepcopy(_unwrap_recipe_dict(raw_sw))
            self.state_weights = extract_state_weights_from_recipe(raw_sw)
        else:
            raise TypeError(f"state_weights must be dict or JSON path; got {type(raw_sw).__name__}")

        if not isinstance(self.overrides, dict):
            raise TypeError(f"overrides must be a dict, got {type(self.overrides).__name__}")
        self.overrides = copy.deepcopy(self.overrides)

        # Coerce advance_on conditions
        if isinstance(self.advance_on, StageCondition):
            self.advance_on = [self.advance_on]
        elif isinstance(self.advance_on, dict):
            self.advance_on = [StageCondition.from_dict(self.advance_on)]
        elif isinstance(self.advance_on, (list, tuple)):
            self.advance_on = [StageCondition._coerce(c) for c in self.advance_on]
        else:
            raise TypeError(f"advance_on must be a list of StageCondition, got {type(self.advance_on).__name__}")

        self.min_steps = int(self.min_steps)
        if self.min_steps < 0:
            raise ValueError(f"min_steps must be >= 0, got {self.min_steps}")
        self.blend_steps = int(self.blend_steps)
        if self.blend_steps < 0:
            raise ValueError(f"blend_steps must be >= 0, got {self.blend_steps}")

        self.blend_mode = str(self.blend_mode).strip().lower()
        if self.blend_mode not in VALID_BLEND_MODES:
            raise ValueError(f"blend_mode must be one of {VALID_BLEND_MODES}, got {self.blend_mode!r}")

        self.advance_mode = str(self.advance_mode).strip().lower()
        if self.advance_mode not in VALID_ADVANCE_MODES:
            raise ValueError(f"advance_mode must be one of {VALID_ADVANCE_MODES}, got {self.advance_mode!r}")

    def reset_conditions(self) -> None:
        for cond in self.advance_on:
            cond.reset()

    def evaluate_conditions(self, metrics: dict[str, Any]) -> bool:
        """Evaluate all ``advance_on`` conditions once (updating every condition's streak)."""
        if not self.advance_on:
            return False
        results = [c.evaluate(metrics) for c in self.advance_on]
        return all(results) if self.advance_mode == "all" else any(results)

    def to_reward_weights(self) -> RewardWeights:
        """Convert compatible reward weights into a ``RewardWeights`` dataclass."""
        filtered = {k: float(v) for k, v in self.reward_weights.items() if k in _REWARD_WEIGHT_FIELDS}
        base = {k: 0.0 for k in _REWARD_WEIGHT_FIELDS}
        base.update(filtered)
        return RewardWeights.from_dict(base)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "reward_weights": {k: float(v) for k, v in self.reward_weights.items()},
            "state_weights": {k: float(v) for k, v in self.state_weights.items()},
            "overrides": _sanitize_json(self.overrides),
            "advance_on": [c.to_dict() for c in self.advance_on],
            "min_steps": int(self.min_steps),
            "blend_steps": int(self.blend_steps),
            "blend_mode": self.blend_mode,
            "advance_mode": self.advance_mode,
        }
        if self.reward_recipe is not None:
            d["reward_recipe"] = _sanitize_json(self.reward_recipe)
        if self.state_recipe is not None:
            d["state_recipe"] = _sanitize_json(self.state_recipe)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurriculumStage":
        if not isinstance(data, dict):
            raise ValueError("CurriculumStage config must be a dict")
        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            reward_weights=data.get("reward_weights", {}),
            state_weights=data.get("state_weights", {}),
            overrides=dict(data.get("overrides", {})),
            advance_on=[StageCondition.from_dict(c) for c in data.get("advance_on", [])],
            min_steps=int(data.get("min_steps", 0)),
            blend_steps=int(data.get("blend_steps", 0)),
            blend_mode=str(data.get("blend_mode", "linear")),
            advance_mode=str(data.get("advance_mode", "all")),
            reward_recipe=copy.deepcopy(data["reward_recipe"]) if isinstance(data.get("reward_recipe"), dict) else None,
            state_recipe=copy.deepcopy(data["state_recipe"]) if isinstance(data.get("state_recipe"), dict) else None,
        )


# --------------------------------------------------------------------------- CurriculumScheduler
class CurriculumScheduler:
    """Stat-driven multi-stage curriculum scheduler with smooth weight blending.

    Evaluates live training/eval metrics via :meth:`step`, advances stages only once
    ``min_steps`` and all ``advance_on`` patience conditions are satisfied, smoothly
    interpolates reward and state weights across ``blend_steps``, and supports in-place
    updates to EclipseRL rewards and full checkpoint resume.
    """

    SCHEMA_VERSION = "eclipse_rl.curriculum.v1"

    def __init__(
        self,
        stages: list[CurriculumStage],
        *,
        name: str = "EclipseRL Curriculum",
        description: str = "",
        blend_mode: str | None = None,
    ) -> None:
        if not stages:
            raise ValueError("CurriculumScheduler requires at least one CurriculumStage")
        coerced: list[CurriculumStage] = []
        for s in stages:
            if isinstance(s, CurriculumStage):
                coerced.append(s)
            elif isinstance(s, dict):
                coerced.append(CurriculumStage.from_dict(s))
            else:
                raise TypeError(f"Each stage must be a CurriculumStage or dict, got {type(s).__name__}")

        if blend_mode is not None:
            bm = str(blend_mode).strip().lower()
            if bm not in VALID_BLEND_MODES:
                raise ValueError(f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}")
            self._default_blend_mode: str | None = bm
        else:
            self._default_blend_mode = None

        self.name = str(name or "EclipseRL Curriculum").strip()
        self.description = str(description or "").strip()
        self.stages: list[CurriculumStage] = coerced

        # Runtime state
        self._stage_index: int = 0
        self._stage_entered_step: float = 0.0
        self._last_step: float = 0.0
        self._implicit_step: int = 0
        self._alpha: float = 1.0
        self._blend_weight: float = 1.0
        self._blend_from_rewards: dict[str, float] = dict(self.stages[0].reward_weights)
        self._blend_from_states: dict[str, float] = dict(self.stages[0].state_weights)
        self._effective_rewards: dict[str, float] = dict(self.stages[0].reward_weights)
        self._effective_states: dict[str, float] = dict(self.stages[0].state_weights)
        self._history: list[dict[str, Any]] = []
        self._last_metrics: dict[str, float] = {}

    # ---- Properties ----
    @property
    def stage_index(self) -> int:
        return self._stage_index

    @property
    def current_stage(self) -> CurriculumStage:
        return self.stages[self._stage_index]

    @property
    def is_final_stage(self) -> bool:
        return self._stage_index >= len(self.stages) - 1

    @property
    def alpha(self) -> float:
        """Raw linear blend progress in ``[0.0, 1.0]`` since entering the current stage."""
        return self._alpha

    @property
    def blend_weight(self) -> float:
        """Eased interpolation weight in ``[0.0, 1.0]`` (linear or cosine)."""
        return self._blend_weight

    @property
    def reward_weights(self) -> dict[str, float]:
        """Current effective (possibly blended) reward weights."""
        return dict(self._effective_rewards)

    @property
    def state_weights(self) -> dict[str, float]:
        """Current effective (possibly blended) state-setter weights."""
        return dict(self._effective_states)

    @property
    def overrides(self) -> dict[str, Any]:
        """Current stage hyperparameter/environment overrides."""
        return copy.deepcopy(self.current_stage.overrides)

    @property
    def history(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._history)

    def _active_blend_mode(self, stage: CurriculumStage) -> str:
        return self._default_blend_mode if self._default_blend_mode is not None else stage.blend_mode

    def _recompute_effective_weights(self, steps_in_stage: float) -> None:
        stage = self.current_stage
        if self._stage_index == 0 and not self._history:
            self._alpha = 1.0
            self._blend_weight = 1.0
            self._effective_rewards = dict(stage.reward_weights)
            self._effective_states = dict(stage.state_weights)
            return

        if stage.blend_steps <= 0:
            self._alpha = 1.0
            self._blend_weight = 1.0
        else:
            raw = max(0.0, min(1.0, float(steps_in_stage) / float(stage.blend_steps)))
            self._alpha = raw
            self._blend_weight = _ease_alpha(raw, self._active_blend_mode(stage))

        self._effective_rewards = _blend_dicts(
            self._blend_from_rewards,
            stage.reward_weights,
            self._blend_weight,
        )
        self._effective_states = _blend_dicts(
            self._blend_from_states,
            stage.state_weights,
            self._blend_weight,
        )

    def _transition_to(
        self,
        new_index: int,
        current_step: float,
        *,
        metrics: dict[str, Any] | None = None,
        reason: str = "conditions_met",
        blend: bool = True,
    ) -> str:
        if not (0 <= new_index < len(self.stages)):
            raise IndexError(f"Stage index {new_index} out of range [0, {len(self.stages) - 1}]")
        prev_index = self._stage_index
        prev_name = self.stages[prev_index].name

        # Snapshot current effective weights for C0-continuous blending
        if blend:
            self._blend_from_rewards = dict(self._effective_rewards)
            self._blend_from_states = dict(self._effective_states)
        else:
            self._blend_from_rewards = dict(self.stages[new_index].reward_weights)
            self._blend_from_states = dict(self.stages[new_index].state_weights)

        self._stage_index = new_index
        self._stage_entered_step = float(current_step)
        self.stages[new_index].reset_conditions()

        self._history.append({
            "from_index": prev_index,
            "to_index": new_index,
            "from_stage": prev_name,
            "to_stage": self.stages[new_index].name,
            "step": float(current_step),
            "reason": str(reason),
            "metrics": _sanitize_json(metrics or {}),
            "timestamp": time.time(),
        })

        if blend and self.stages[new_index].blend_steps > 0:
            self._recompute_effective_weights(0.0)
        else:
            self._alpha = 1.0
            self._blend_weight = 1.0
            self._effective_rewards = _blend_dicts(
                self._blend_from_rewards,
                self.stages[new_index].reward_weights,
                1.0,
            )
            self._effective_states = _blend_dicts(
                self._blend_from_states,
                self.stages[new_index].state_weights,
                1.0,
            )
        return prev_name

    def advance(self, step: float | None = None, *, reason: str = "manual", blend: bool = True) -> bool:
        """Manually advance to the next stage if not already on the final stage."""
        if self.is_final_stage:
            return False
        cur_step = self._last_step if step is None else float(step)
        self._last_step = cur_step
        self._transition_to(self._stage_index + 1, cur_step, reason=reason, blend=blend)
        return True

    def set_stage(self, index: int, step: float | None = None, *, blend: bool = True) -> None:
        """Jump directly to stage ``index`` (useful for UI controls or resume overrides)."""
        cur_step = self._last_step if step is None else float(step)
        self._last_step = cur_step
        self._transition_to(int(index), cur_step, reason="set_stage", blend=blend)

    def step(self, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        """Evaluate live metrics, advance stage if warranted, and return effective weights & overrides.

        Args:
            metrics: Dictionary of live training/evaluation metrics (e.g. ``steps``, ``touch_rate``,
                ``goal_rate``, ``explained_variance``, ``eval_win_rate``, ``elo``).

        Returns:
            Dictionary containing:
              - ``stage_index`` (int)
              - ``stage_name`` (str)
              - ``transitioned`` (bool)
              - ``previous_stage`` (str | None)
              - ``alpha`` (float in ``0..1``, raw blend progress)
              - ``blend_weight`` (float in ``0..1``, linear/cosine eased weight)
              - ``blending`` (bool)
              - ``steps`` (float)
              - ``steps_in_stage`` (float)
              - ``reward_weights`` (dict[str, float])
              - ``state_weights`` (dict[str, float])
              - ``overrides`` (dict[str, Any])
        """
        m = dict(metrics) if metrics is not None else {}

        # Resolve current step counter
        step_val = _lookup_metric(m, "steps")
        if step_val is not None:
            cur_step = float(step_val)
        else:
            self._implicit_step += 1
            cur_step = float(self._implicit_step)
        self._last_step = cur_step

        # Record clean numeric metrics for status display
        for k, v in m.items():
            if _is_finite_number(v):
                self._last_metrics[str(k)] = float(v)

        # Update blend weights for the current stage BEFORE checking advancement so any
        # mid-blend transition snapshots the exact up-to-date interpolated weights.
        steps_in_stage = max(0.0, cur_step - self._stage_entered_step)
        self._recompute_effective_weights(steps_in_stage)

        transitioned = False
        previous_stage: str | None = None

        if not self.is_final_stage:
            stage = self.current_stage
            conds_met = stage.evaluate_conditions(m)
            if conds_met and steps_in_stage >= float(stage.min_steps):
                previous_stage = self._transition_to(
                    self._stage_index + 1,
                    cur_step,
                    metrics=m,
                    reason="conditions_met",
                    blend=True,
                )
                transitioned = True
                steps_in_stage = 0.0

        stage = self.current_stage
        return {
            "stage_index": self._stage_index,
            "stage_name": stage.name,
            "transitioned": transitioned,
            "previous_stage": previous_stage,
            "alpha": float(self._alpha),
            "blend_weight": float(self._blend_weight),
            "blending": bool(self._alpha < 1.0),
            "steps": float(cur_step),
            "steps_in_stage": float(steps_in_stage),
            "reward_weights": dict(self._effective_rewards),
            "state_weights": dict(self._effective_states),
            "overrides": copy.deepcopy(stage.overrides),
        }

    # ---- In-place application helpers ----
    def apply_to_reward(
        self,
        reward_fn: Any,
        reward_weights: dict[str, float] | None = None,
        *,
        zero_missing: bool = False,
    ) -> dict[str, float]:
        """Update an EclipseRL reward object's weights in-place without reallocation.

        Supports:
          - ``RewardWeights`` dataclass directly
          - ``ConfigurableReward`` (mutates ``reward_fn.weights`` in-place)
          - ``CombinedReward`` (updates atomic ``ConfigurableReward`` entries, mode/custom
            entry scales, and appends newly activated ``REWARD_TERM_NAMES`` terms when needed)
          - ``DefaultReward`` (maps ``goal``, ``touch``, ``to_ball``, ``ball_to_goal``, ``face_ball``)
          - Any custom/mode reward exposing ``.weights`` dict/object, ``<key>``, or ``w_<key>`` attributes

        Returns:
            Dictionary of weights that were applied.
        """
        weights = dict(self._effective_rewards if reward_weights is None else reward_weights)
        applied: dict[str, float] = {}

        if reward_fn is None:
            return applied

        # 1. Direct RewardWeights dataclass
        if isinstance(reward_fn, RewardWeights):
            self._apply_to_reward_weights_obj(reward_fn, weights, applied, zero_missing=zero_missing)
            return applied

        # 2. ConfigurableReward (has .weights: RewardWeights)
        if isinstance(reward_fn, ConfigurableReward):
            self._apply_to_reward_weights_obj(reward_fn.weights, weights, applied, zero_missing=zero_missing)
            return applied

        # 3. CombinedReward (duck-typed + class check to avoid circular import)
        entries = getattr(reward_fn, "entries", None)
        if isinstance(entries, list):
            self._apply_to_combined_reward(reward_fn, weights, applied, zero_missing=zero_missing)
            return applied

        # 4. DefaultReward or any reward with .weights / w_<key> / <key> attributes
        weights_attr = getattr(reward_fn, "weights", None)
        if isinstance(weights_attr, RewardWeights):
            self._apply_to_reward_weights_obj(weights_attr, weights, applied, zero_missing=zero_missing)
            return applied

        if isinstance(weights_attr, dict):
            if zero_missing:
                for k in list(weights_attr.keys()):
                    if k not in weights:
                        weights_attr[k] = 0.0
            for k, v in weights.items():
                fv = float(v)
                weights_attr[k] = fv
                applied[k] = fv
            return applied

        # Attribute alias mapping for DefaultReward (w_vel_to_ball <-> to_ball)
        attr_aliases = {
            "to_ball": ("w_to_ball", "w_vel_to_ball"),
            "vel_to_ball": ("w_vel_to_ball", "w_to_ball"),
        }
        for k, v in weights.items():
            fv = float(v)
            if weights_attr is not None and hasattr(weights_attr, k):
                setattr(weights_attr, k, fv)
                applied[k] = fv
            elif hasattr(reward_fn, k):
                setattr(reward_fn, k, fv)
                applied[k] = fv
            elif hasattr(reward_fn, f"w_{k}"):
                setattr(reward_fn, f"w_{k}", fv)
                applied[k] = fv
            else:
                for alt in attr_aliases.get(k, ()):
                    if hasattr(reward_fn, alt):
                        setattr(reward_fn, alt, fv)
                        applied[k] = fv
                        break
        return applied

    @staticmethod
    def _apply_to_reward_weights_obj(
        rw_obj: RewardWeights,
        weights: dict[str, float],
        applied: dict[str, float],
        *,
        zero_missing: bool = False,
    ) -> None:
        if zero_missing:
            for term in REWARD_TERM_NAMES:
                if term not in weights:
                    setattr(rw_obj, term, 0.0)
                    applied[term] = 0.0
        for k, v in weights.items():
            if k in _REWARD_WEIGHT_FIELDS and hasattr(rw_obj, k):
                fv = float(v)
                setattr(rw_obj, k, fv)
                applied[k] = fv

    @staticmethod
    def _apply_to_combined_reward(
        combined: Any,
        weights: dict[str, float],
        applied: dict[str, float],
        *,
        zero_missing: bool = False,
    ) -> None:
        entries: list[tuple[str, float, Any]] = combined.entries
        covered_atomic: set[str] = set()
        force_pytorch = True

        for idx, entry in enumerate(entries):
            key, scale, fn = entry
            if isinstance(fn, ConfigurableReward):
                force_pytorch = bool(fn.force_pytorch)
                # Studio's build_reward_from_recipe creates 1 atomic term per ConfigurableReward entry
                base_key = key.rsplit("_", 1)[0] if (key not in REWARD_TERM_NAMES and "_" in key and key.rsplit("_", 1)[1].isdigit()) else key
                if key in weights and base_key in REWARD_TERM_NAMES:
                    fv = float(weights[key])
                    setattr(fn.weights, base_key, fv)
                    applied[key] = fv
                    covered_atomic.add(base_key)
                elif base_key in weights and base_key in REWARD_TERM_NAMES:
                    fv = float(weights[base_key])
                    setattr(fn.weights, base_key, fv)
                    applied[base_key] = fv
                    covered_atomic.add(base_key)
                elif key in weights:
                    fv = float(weights[key])
                    entries[idx] = (key, fv, fn)
                    applied[key] = fv
                else:
                    # Multi-term ConfigurableReward inside CombinedReward or zero_missing
                    active_terms = fn.weights.active_terms()
                    if zero_missing and base_key in REWARD_TERM_NAMES:
                        setattr(fn.weights, base_key, 0.0)
                        applied[base_key] = 0.0
                        covered_atomic.add(base_key)
                    else:
                        for term in active_terms:
                            if term in weights:
                                fv = float(weights[term])
                                setattr(fn.weights, term, fv)
                                applied[term] = fv
                                covered_atomic.add(term)

                # Propagate team_spirit / zero_sum if present in weights
                for global_k in ("team_spirit", "zero_sum"):
                    if global_k in weights:
                        fv = max(0.0, min(1.0, float(weights[global_k])))
                        setattr(fn.weights, global_k, fv)
                        applied[global_k] = fv
            else:
                if key in weights:
                    fv = float(weights[key])
                    entries[idx] = (key, fv, fn)
                    applied[key] = fv
                elif zero_missing:
                    entries[idx] = (key, 0.0, fn)
                    applied[key] = 0.0
                # Also update matching scalar parameters (e.g. w_dunk) on mode rewards if directly specified
                for k, v in weights.items():
                    if k == key:
                        continue
                    if hasattr(fn, k) and k.startswith("w_"):
                        fv = float(v)
                        setattr(fn, k, fv)
                        applied[k] = fv

        # Activate any newly introduced atomic reward term that wasn't yet in CombinedReward.entries
        ts = max(0.0, min(1.0, float(weights.get("team_spirit", 0.0))))
        zs = max(0.0, min(1.0, float(weights.get("zero_sum", 0.0))))
        for k, v in weights.items():
            if k in REWARD_TERM_NAMES and k not in covered_atomic:
                fv = float(v)
                if fv == 0.0:
                    continue
                rw_kwargs = {t: 0.0 for t in REWARD_TERM_NAMES}
                rw_kwargs[k] = fv
                rw_kwargs["team_spirit"] = ts
                rw_kwargs["zero_sum"] = zs
                entries.append((k, 1.0, ConfigurableReward(RewardWeights(**rw_kwargs), force_pytorch=force_pytorch)))
                applied[k] = fv

    def apply_overrides(self, ppo: Any = None, env: Any = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Apply current stage ``overrides`` (e.g. ``gamma``, ``ent_coef``, ``lr``) to PPO/Env objects."""
        ov = dict(self.current_stage.overrides if overrides is None else overrides)
        applied: dict[str, Any] = {}

        if ppo is not None:
            cfg = getattr(ppo, "cfg", None)
            if "lr" in ov and ov["lr"] is not None:
                new_lr = float(ov["lr"])
                if cfg is not None and hasattr(cfg, "lr"):
                    cfg.lr = new_lr
                opt = getattr(ppo, "opt", None)
                if opt is not None and hasattr(opt, "param_groups"):
                    for g in opt.param_groups:
                        if g.get("is_muon"):
                            continue
                        lr_val = g.get("lr")
                        if hasattr(lr_val, "fill_"):
                            lr_val.fill_(new_lr)
                        else:
                            g["lr"] = new_lr
                lr_tensor = getattr(ppo, "_lr", None)
                if lr_tensor is not None and hasattr(lr_tensor, "fill_"):
                    lr_tensor.fill_(new_lr)
                applied["lr"] = new_lr

            for key in ("gamma", "gae_lambda", "ent_coef", "target_entropy", "clip", "vf_coef"):
                if key in ov and cfg is not None and hasattr(cfg, key):
                    val = None if ov[key] is None else float(ov[key])
                    setattr(cfg, key, val)
                    applied[key] = val

        if env is not None:
            for key, val in ov.items():
                if key not in applied and hasattr(env, key):
                    setattr(env, key, val)
                    applied[key] = val

        return applied

    def build_starts(self, pool: int = 4096, state_weights: dict[str, float] | None = None) -> Any:
        """Build an EclipseRL ``Starts`` object from the effective ``state_weights`` (None if 100% kickoff)."""
        from .starts import SITUATIONS, Starts

        sw = dict(self._effective_states if state_weights is None else state_weights)
        positive = {k: float(v) for k, v in sw.items() if float(v) > 0.0}
        if not positive:
            return None
        total = sum(positive.values())
        if total <= 0.0:
            return None

        shares: dict[str, float] = {}
        for k, v in positive.items():
            if k == "kickoff":
                continue
            if k in SITUATIONS:
                shares[k] = v / total

        if not shares:
            return None
        share_sum = sum(shares.values())
        if share_sum > 1.0:
            scale = 0.999999 / share_sum
            shares = {k: v * scale for k, v in shares.items()}
        return Starts(pool=pool, **shares)

    # ---- Serialization (JSON) ----
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema": self.SCHEMA_VERSION,
            "name": self.name,
            "description": self.description,
            "stages": [s.to_dict() for s in self.stages],
        }
        if self._default_blend_mode is not None:
            d["blend_mode"] = self._default_blend_mode
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CurriculumScheduler":
        if not isinstance(data, dict):
            raise ValueError("Curriculum config must be a dict")
        raw_stages = data.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError("Curriculum config must contain a non-empty 'stages' list")
        sched = cls(
            stages=[CurriculumStage.from_dict(s) for s in raw_stages],
            name=str(data.get("name", "EclipseRL Curriculum")),
            description=str(data.get("description", "")),
            blend_mode=data.get("blend_mode"),
        )
        if isinstance(data.get("state"), dict):
            sched.load_state_dict(data["state"])
        return sched

    def to_json(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        indent: int = 2,
        include_state: bool = False,
    ) -> str:
        """Serialize the curriculum definition (and optionally runtime state) to JSON.

        If ``path`` is provided, writes the JSON file atomically and returns the serialized string.
        """
        payload = self.to_dict()
        if include_state:
            payload["state"] = self.state_dict()
        text = json.dumps(_sanitize_json(payload), indent=indent, ensure_ascii=False)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.tmp")
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, target)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
        return text

    @classmethod
    def from_json(cls, source: str | os.PathLike[str]) -> "CurriculumScheduler":
        """Deserialize a ``CurriculumScheduler`` from a JSON string or a path to a JSON file."""
        if isinstance(source, os.PathLike):
            raw = Path(source).read_text(encoding="utf-8")
        elif isinstance(source, str):
            stripped = source.lstrip()
            if stripped.startswith("{"):
                raw = source
            else:
                raw = Path(source).read_text(encoding="utf-8")
        else:
            raise TypeError(f"from_json expects a JSON string or file path, got {type(source).__name__}")
        data = json.loads(raw)
        return cls.from_dict(data)

    # ---- Checkpoint state_dict / load_state_dict ----
    def state_dict(self) -> dict[str, Any]:
        """Return full runtime state for checkpoint persistence and exact resume."""
        return _sanitize_json({
            "schema": self.SCHEMA_VERSION,
            "stage_index": int(self._stage_index),
            "stage_entered_step": float(self._stage_entered_step),
            "last_step": float(self._last_step),
            "implicit_step": int(self._implicit_step),
            "alpha": float(self._alpha),
            "blend_weight": float(self._blend_weight),
            "blend_from_rewards": dict(self._blend_from_rewards),
            "blend_from_states": dict(self._blend_from_states),
            "effective_rewards": dict(self._effective_rewards),
            "effective_states": dict(self._effective_states),
            "stage_conditions": [
                [c.state_dict() for c in stage.advance_on] for stage in self.stages
            ],
            "history": copy.deepcopy(self._history),
            "last_metrics": dict(self._last_metrics),
        })

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore runtime state from :meth:`state_dict`."""
        if not isinstance(state, dict):
            raise ValueError("Curriculum state_dict must be a dict")
        idx = int(state.get("stage_index", 0))
        if not (0 <= idx < len(self.stages)):
            raise ValueError(f"Saved stage_index {idx} out of range for {len(self.stages)} stage(s)")

        self._stage_index = idx
        self._stage_entered_step = float(state.get("stage_entered_step", 0.0))
        self._last_step = float(state.get("last_step", self._stage_entered_step))
        self._implicit_step = int(state.get("implicit_step", 0))
        self._alpha = max(0.0, min(1.0, float(state.get("alpha", 1.0))))
        self._blend_weight = max(0.0, min(1.0, float(state.get("blend_weight", self._alpha))))

        bfr = state.get("blend_from_rewards")
        self._blend_from_rewards = (
            {str(k): float(v) for k, v in bfr.items() if _is_finite_number(v)}
            if isinstance(bfr, dict)
            else dict(self.stages[idx].reward_weights)
        )
        bfs = state.get("blend_from_states")
        self._blend_from_states = (
            {str(k): float(v) for k, v in bfs.items() if _is_finite_number(v)}
            if isinstance(bfs, dict)
            else dict(self.stages[idx].state_weights)
        )

        er = state.get("effective_rewards")
        if isinstance(er, dict):
            self._effective_rewards = {str(k): float(v) for k, v in er.items() if _is_finite_number(v)}
        else:
            self._effective_rewards = _blend_dicts(
                self._blend_from_rewards, self.stages[idx].reward_weights, self._blend_weight
            )

        es = state.get("effective_states")
        if isinstance(es, dict):
            self._effective_states = {str(k): float(v) for k, v in es.items() if _is_finite_number(v)}
        else:
            self._effective_states = _blend_dicts(
                self._blend_from_states, self.stages[idx].state_weights, self._blend_weight
            )

        saved_conds = state.get("stage_conditions")
        if isinstance(saved_conds, list):
            for stage, cond_states in zip(self.stages, saved_conds):
                if isinstance(cond_states, list):
                    for cond, cstate in zip(stage.advance_on, cond_states):
                        cond.load_state_dict(cstate)

        hist = state.get("history")
        self._history = copy.deepcopy(hist) if isinstance(hist, list) else []

        lm = state.get("last_metrics")
        self._last_metrics = (
            {str(k): float(v) for k, v in lm.items() if _is_finite_number(v)}
            if isinstance(lm, dict)
            else {}
        )

    # ---- Web UI status snapshot ----
    def status_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable curriculum status snapshot for Web UI / LiveBridge display."""
        stage = self.current_stage
        steps_in_stage = max(0.0, self._last_step - self._stage_entered_step)
        return _sanitize_json({
            "schema": self.SCHEMA_VERSION,
            "name": self.name,
            "description": self.description,
            "stage_index": self._stage_index,
            "stage_count": len(self.stages),
            "stage_name": stage.name,
            "stage_description": stage.description,
            "is_final_stage": self.is_final_stage,
            "alpha": float(self._alpha),
            "blend_weight": float(self._blend_weight),
            "blending": bool(self._alpha < 1.0),
            "blend_mode": self._active_blend_mode(stage),
            "blend_steps": int(stage.blend_steps),
            "steps": float(self._last_step),
            "stage_entered_step": float(self._stage_entered_step),
            "steps_in_stage": float(steps_in_stage),
            "min_steps": int(stage.min_steps),
            "min_steps_met": bool(steps_in_stage >= float(stage.min_steps)),
            "advance_mode": stage.advance_mode,
            "conditions": [c.status_dict() for c in stage.advance_on],
            "reward_weights": dict(self._effective_rewards),
            "state_weights": dict(self._effective_states),
            "overrides": copy.deepcopy(stage.overrides),
            "stages": [
                {
                    "index": i,
                    "name": s.name,
                    "description": s.description,
                    "active": i == self._stage_index,
                    "completed": i < self._stage_index,
                    "min_steps": int(s.min_steps),
                    "blend_steps": int(s.blend_steps),
                    "blend_mode": self._active_blend_mode(s),
                }
                for i, s in enumerate(self.stages)
            ],
            "history": copy.deepcopy(self._history),
            "last_metrics": dict(self._last_metrics),
        })


# --------------------------------------------------------------------------- Built-in Preset Factory
def make_default_curriculum(*, blend_mode: str = "cosine") -> CurriculumScheduler:
    """Create the default 3-stage Rocket League automated curriculum.

    Stages:
      1. **Ball Contact & Speed** — dense ball approach, alignment, touch, and boost shaping
         on kickoff + random starts.
      2. **Shooting, Kickoffs & Aerials** — power hits, aerial touches, physical plays, and
         mixed situational drills with smooth weight blending.
      3. **Full Sparse Competitive** — goal/concede-focused sparse objective with high team
         spirit, zero-sum pressure, PFSP opponents, and competitive start distribution.
    """
    bm = str(blend_mode).strip().lower()
    if bm not in VALID_BLEND_MODES:
        raise ValueError(f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}")

    stage_1 = CurriculumStage(
        name="Ball Contact & Speed",
        description=(
            "Dense shaping for rapid ball approach, nose alignment, reliable first touches, "
            "and boost pickup across kickoffs and randomized spawns."
        ),
        reward_weights=RewardWeights(
            goal=10.0,
            concede=-10.0,
            touch=2.0,
            hard_touch=0.5,
            air_touch=0.0,
            ball_to_goal=0.6,
            to_ball=0.4,
            face_ball=0.08,
            air=0.0,
            boost_pickup=0.3,
            boost_held=0.02,
            bump=0.0,
            demo=0.0,
            demoed=0.0,
            team_spirit=0.0,
            zero_sum=0.0,
        ),
        state_weights={
            "kickoff": 0.40,
            "random": 0.60,
        },
        overrides={
            "gamma": 0.99,
            "ent_coef": 0.015,
            "opponent_pfsp": False,
        },
        min_steps=2_000_000,
        blend_steps=0,
        blend_mode=bm,
        advance_on=[
            StageCondition(metric="touch_rate", op=">=", threshold=0.25, patience=3),
            StageCondition(metric="explained_variance", op=">=", threshold=0.50, patience=3),
        ],
    )

    stage_2 = CurriculumStage(
        name="Shooting, Kickoffs & Aerials",
        description=(
            "Dial down dense ball-chasing while emphasizing power shots, aerial touches, "
            "kickoffs, wall plays, and saves."
        ),
        reward_weights=RewardWeights(
            goal=12.0,
            concede=-12.0,
            touch=0.8,
            hard_touch=1.8,
            air_touch=2.5,
            ball_to_goal=0.8,
            to_ball=0.1,
            face_ball=0.02,
            air=0.04,
            boost_pickup=0.2,
            boost_held=0.03,
            bump=0.5,
            demo=2.0,
            demoed=-2.0,
            team_spirit=0.3,
            zero_sum=0.0,
        ),
        state_weights={
            "kickoff": 0.40,
            "air": 0.20,
            "shot": 0.20,
            "wall": 0.10,
            "dribble": 0.10,
        },
        overrides={
            "gamma": 0.993,
            "ent_coef": 0.01,
            "opponent_pfsp": True,
        },
        min_steps=5_000_000,
        blend_steps=1_000_000,
        blend_mode=bm,
        advance_on=[
            StageCondition(metric="goal_rate", op=">=", threshold=0.35, patience=3),
            StageCondition(
                any_of=[
                    StageCondition(metric="eval_win_rate", op=">=", threshold=0.55, patience=3),
                    StageCondition(metric="elo", op=">=", threshold=1200.0, patience=3),
                ]
            ),
        ],
    )

    stage_3 = CurriculumStage(
        name="Full Sparse Competitive",
        description=(
            "Match-play sparse objective dominated by scoring and conceding with high team "
            "spirit, zero-sum pressure, and PFSP self-play."
        ),
        reward_weights=RewardWeights(
            goal=15.0,
            concede=-15.0,
            touch=0.0,
            hard_touch=0.2,
            air_touch=0.3,
            ball_to_goal=0.1,
            to_ball=0.0,
            face_ball=0.0,
            air=0.0,
            boost_pickup=0.05,
            boost_held=0.02,
            bump=0.5,
            demo=3.0,
            demoed=-3.0,
            team_spirit=0.8,
            zero_sum=0.5,
        ),
        state_weights={
            "kickoff": 0.75,
            "shot": 0.10,
            "air": 0.10,
            "wall": 0.05,
        },
        overrides={
            "gamma": 0.995,
            "ent_coef": 0.005,
            "opponent_pfsp": True,
        },
        min_steps=0,
        blend_steps=2_000_000,
        blend_mode=bm,
        advance_on=[],
    )

    return CurriculumScheduler(
        stages=[stage_1, stage_2, stage_3],
        name="Default 3-Stage Rocket League Curriculum",
        description=(
            "Stage 1: Ball Contact & Speed -> Stage 2: Shooting, Kickoffs & Aerials -> "
            "Stage 3: Full Sparse Competitive"
        ),
    )


__all__ = [
    "VALID_OPS",
    "VALID_BLEND_MODES",
    "VALID_ADVANCE_MODES",
    "StageCondition",
    "CurriculumStage",
    "CurriculumScheduler",
    "extract_reward_weights_from_recipe",
    "extract_state_weights_from_recipe",
    "make_default_curriculum",
]
