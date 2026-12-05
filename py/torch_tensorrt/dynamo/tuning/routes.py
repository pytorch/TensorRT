"""Build-route expression parsing and expansion (trtexec sampleTuning parity)."""

from __future__ import annotations

import itertools
import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

_BRACKET_VALUES_RE = re.compile(r"\[([^\]]*)\]")
_MIXED_MAX_KNOBS = 10
_MIXED_FAST_MAX_KNOBS = 7
TWO_PHASE_SEARCHES = frozenset({"mixed", "mixed-fast"})


@dataclass
class BuildRouteKnobDef:
    option: str
    allowed_values: str
    default_value: str
    help: str
    values: List[str] = field(default_factory=list)
    is_bounded: bool = False


@dataclass
class BuildRouteParsedExpr:
    knob_name: str
    values: List[str]
    is_fixed: bool = False


class BuildRouteKnobDatabase:
    """Knob definitions loaded from ``IBuilderConfig.all_build_routes`` JSON."""

    def __init__(self) -> None:
        self._knobs: Dict[str, BuildRouteKnobDef] = {}
        self._knob_order: List[str] = []
        self.tuner_version: str = "unknown"

    def load_from_json(self, json_str: str) -> bool:
        self._knobs.clear()
        self._knob_order.clear()
        self.tuner_version = "unknown"
        if not json_str or not json_str.strip():
            return False
        try:
            root = json.loads(json_str)
        except json.JSONDecodeError:
            return False

        if isinstance(root.get("tuner_version"), str):
            self.tuner_version = root["tuner_version"]

        options = root.get("tuner_options")
        if not isinstance(options, list):
            return False

        for item in options:
            if not isinstance(item, dict):
                continue
            option = item.get("option", "")
            if not option:
                continue
            allowed = item.get("allowed_values", "") or ""
            values = self.parse_allowed_values(allowed)
            knob = BuildRouteKnobDef(
                option=option,
                allowed_values=allowed,
                default_value=str(item.get("default_value", "")),
                help=str(item.get("help", "")),
                values=values,
                is_bounded=bool(values),
            )
            self._knob_order.append(option)
            self._knobs[option] = knob
        return bool(self._knobs)

    @staticmethod
    def parse_allowed_values(allowed_str: str) -> List[str]:
        match = _BRACKET_VALUES_RE.search(allowed_str)
        if not match:
            return []
        values_str = match.group(1)
        if "..." in values_str:  # "..." is open-ended range marker
            return []
        return [v.strip() for v in values_str.split("|") if v.strip()]

    def has_knob(self, knob_name: str) -> bool:
        return knob_name in self._knobs

    def get_knob(self, knob_name: str) -> Optional[BuildRouteKnobDef]:
        return self._knobs.get(knob_name)

    def get_default_value(self, knob_name: str) -> str:
        knob = self.get_knob(knob_name)
        return knob.default_value if knob is not None else ""

    def is_bounded(self, knob_name: str) -> bool:
        knob = self.get_knob(knob_name)
        return knob.is_bounded if knob is not None else False

    def validate_values(self, knob_name: str, values: Sequence[str]) -> bool:
        knob = self.get_knob(knob_name)
        if knob is None or not knob.is_bounded:
            return False
        allowed = set(knob.values)
        return all(v in allowed for v in values)

    def build_default_path(self) -> str:
        parts = []
        for name in self._knob_order:
            knob = self._knobs[name]
            parts.append(f"{knob.option}={knob.default_value}")
        return " ".join(parts)


class BuildRouteExprParser:
    """Parse ``-knob=[a|b] -fixed=on`` expressions against a knob database."""

    def __init__(self, db: BuildRouteKnobDatabase) -> None:
        self._db = db
        self.error: str = ""

    def parse(self, input_str: str) -> Optional[List[BuildRouteParsedExpr]]:
        self.error = ""
        if not input_str:
            self.error = "Empty input"
            return None
        tokens = self.tokenize(input_str)
        if not tokens:
            self.error = "No expressions found"
            return None
        result: List[BuildRouteParsedExpr] = []
        for token in tokens:
            expr = self._parse_expr(token)
            if expr is None:
                return None
            result.append(expr)
        return result

    @staticmethod
    def tokenize(input_str: str) -> List[str]:
        tokens: List[str] = []
        current: List[str] = []
        bracket_depth = 0
        for c in input_str:
            if c == "[":
                bracket_depth += 1
                current.append(c)
            elif c == "]":
                bracket_depth -= 1
                current.append(c)
            elif c == " " and bracket_depth == 0:
                if current:
                    tokens.append("".join(current))
                    current = []
            else:
                current.append(c)
        if current:
            tokens.append("".join(current))
        return tokens

    def _parse_expr(self, expr: str) -> Optional[BuildRouteParsedExpr]:
        eq_pos = expr.find("=")
        if eq_pos < 0:
            self.error = f"Invalid expression (no '='): {expr}"
            return None
        knob_name = expr[:eq_pos].strip(" \t")
        if not self._db.has_knob(knob_name):
            self.error = f"Unknown knob: {knob_name}"
            return None
        raw_value = expr[eq_pos + 1 :]
        open_bracket = raw_value.find("[")
        close_bracket = raw_value.find("]")
        if open_bracket >= 0 and close_bracket > open_bracket:
            if raw_value[:open_bracket].strip(" \t"):
                self.error = (
                    f"Invalid expression format (unexpected content before '['): {expr}"
                )
                return None
            if raw_value[close_bracket + 1 :].strip(" \t"):
                self.error = (
                    f"Invalid expression format (unexpected content after ']'): {expr}"
                )
                return None
            inner = raw_value[open_bracket + 1 : close_bracket]
            if "..." in inner:
                self.error = f"Unbounded expression not allowed: {expr}"
                return None
            values = [v.strip(" \t") for v in inner.split("|")]
            values = [v for v in values if v]
            if not values:
                self.error = f"Empty value list in expression: {expr}"
                return None
            seen_values: set[str] = set()
            for v in values:
                if v in seen_values:
                    self.error = f"Duplicate value '{v}' in expression: {expr}"
                    return None
                seen_values.add(v)
            if not self._db.validate_values(knob_name, values):
                knob = self._db.get_knob(knob_name)
                if knob is not None and not knob.is_bounded:
                    self.error = f"Knob has unbounded values ({knob.allowed_values}): {knob_name}"
                else:
                    self.error = f"Invalid values for knob {knob_name}: {expr}"
                return None
            return BuildRouteParsedExpr(
                knob_name=knob_name, values=values, is_fixed=False
            )

        value_str = raw_value.strip(" \t")
        if value_str == "int32_t":
            self.error = f"Unbounded expression 'int32_t' not allowed: {expr}"
            return None
        if self._db.is_bounded(knob_name) and not self._db.validate_values(
            knob_name, [value_str]
        ):
            self.error = f"Invalid value for knob {knob_name}: {value_str}"
            return None
        return BuildRouteParsedExpr(
            knob_name=knob_name, values=[value_str], is_fixed=True
        )


def _route_from_assignment(names: Sequence[str], values: Sequence[str]) -> str:
    return " ".join(f"{n}={v}" for n, v in zip(names, values))


def expand_routes_full(exprs: Sequence[BuildRouteParsedExpr]) -> List[str]:
    """Cartesian product over variable knobs (trtexec ``full``)."""
    if not exprs:
        return []
    names = [e.knob_name for e in exprs]
    value_lists = [e.values for e in exprs]
    return [
        _route_from_assignment(names, combo)
        for combo in itertools.product(*value_lists)
    ]


def _baseline_values(
    exprs: Sequence[BuildRouteParsedExpr], db: BuildRouteKnobDatabase
) -> List[str]:
    defaults: List[str] = []
    for e in exprs:
        if e.is_fixed:
            defaults.append(e.values[0])
        else:
            defaults.append(db.get_default_value(e.knob_name))
    return defaults


def _iter_fast_variants(
    exprs: Sequence[BuildRouteParsedExpr], names: Sequence[str], defaults: Sequence[str]
) -> Iterator[Tuple[int, str, str]]:
    """Yield one-knob variants in trtexec FastSearch order (right-to-left knobs)."""
    for i in range(len(exprs) - 1, -1, -1):
        e = exprs[i]
        if e.is_fixed:
            continue
        for val in e.values:
            if val == defaults[i]:
                continue
            combo = list(defaults)
            combo[i] = val
            yield i, val, _route_from_assignment(names, combo)


def expand_routes_fast(
    exprs: Sequence[BuildRouteParsedExpr], db: BuildRouteKnobDatabase
) -> List[str]:
    """Baseline (defaults) + one-knob-at-a-time variants (trtexec ``fast``)."""
    if not exprs:
        return []
    names = [e.knob_name for e in exprs]
    defaults = _baseline_values(exprs, db)
    return [
        _route_from_assignment(names, defaults),
        *(route for _, _, route in _iter_fast_variants(exprs, names, defaults)),
    ]


def _select_top_positive_knobs(
    exprs: Sequence[BuildRouteParsedExpr],
    db: BuildRouteKnobDatabase,
    gpu_times: Sequence[Optional[float]],
    max_knobs: int,
) -> List[Tuple[int, str]]:
    """Select top improving knobs in trtexec ``selectTopPositiveKnobs`` order."""
    baseline = gpu_times[0] if gpu_times else None
    if baseline is None or not math.isfinite(baseline) or baseline <= 0.0:
        return []

    names = [e.knob_name for e in exprs]
    defaults = _baseline_values(exprs, db)
    best_by_knob: Dict[int, Tuple[float, str]] = {}
    for (i, value, _), latency in zip(
        _iter_fast_variants(exprs, names, defaults), gpu_times[1:]
    ):
        if (
            latency is None
            or not math.isfinite(latency)
            or latency <= 0.0
            or latency >= baseline
        ):
            continue
        prev = best_by_knob.get(i)
        if prev is None or (latency, value) < prev:
            best_by_knob[i] = (latency, value)

    ranked_knobs = sorted(
        best_by_knob,
        key=lambda i: (best_by_knob[i][0], i, best_by_knob[i][1]),
    )
    return [(i, best_by_knob[i][1]) for i in ranked_knobs[:max_knobs]]


def expand_routes_mixed(
    exprs: Sequence[BuildRouteParsedExpr],
    db: BuildRouteKnobDatabase,
    positive_knob_indices: Sequence[int],
) -> List[str]:
    """Exhaustive sweep over knobs that improved latency in the fast phase."""
    positive = set(positive_knob_indices)
    if len(positive) < 2 or not exprs:
        return []

    names = [e.knob_name for e in exprs]
    defaults = _baseline_values(exprs, db)
    value_lists: List[List[str]] = []
    for i, e in enumerate(exprs):
        if e.is_fixed or i not in positive:
            value_lists.append([defaults[i]])
        else:
            value_lists.append(list(e.values))

    return [
        _route_from_assignment(names, combo)
        for combo in itertools.product(*value_lists)
    ]


def expand_routes_mixed_fast(
    exprs: Sequence[BuildRouteParsedExpr],
    db: BuildRouteKnobDatabase,
    gpu_times: Sequence[Optional[float]],
) -> List[str]:
    """Expand phase-two routes using the best values of up to seven improving knobs."""
    selected = _select_top_positive_knobs(exprs, db, gpu_times, _MIXED_FAST_MAX_KNOBS)
    if len(selected) < 2:
        return []

    names = [e.knob_name for e in exprs]
    defaults = _baseline_values(exprs, db)
    routes = []
    # Start with all selected values, then try subsets, retaining the largest
    # improvements first. Zero- and one-knob subsets already ran in phase one.
    for enabled in itertools.product((True, False), repeat=len(selected)):
        if sum(enabled) < 2:
            continue
        combo = list(defaults)
        for (i, value), use_best in zip(selected, enabled):
            if use_best:
                combo[i] = value
        routes.append(_route_from_assignment(names, combo))
    return routes


def load_tuning_expr_from_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]
    return " ".join(line for line in lines if line)


def resolve_tuning_expression(
    tune_build_routes: Optional[str] = None,
    tune_build_route_file: Optional[str] = None,
) -> Optional[str]:
    if tune_build_routes and tune_build_route_file:
        raise ValueError(
            "Cannot specify both tune_build_routes and tune_build_route_file."
        )
    if tune_build_route_file:
        return load_tuning_expr_from_file(tune_build_route_file)
    return tune_build_routes


def expand_build_routes(
    expression: str,
    search: str,
    db: BuildRouteKnobDatabase,
    *,
    dry_run: bool = False,
) -> Tuple[List[BuildRouteParsedExpr], List[str]]:
    """Parse and expand a tuning expression.

    Returns:
        (parsed_exprs, route_strings). For ``mixed`` and ``mixed-fast``, only the
        fast phase is expanded here; the second phase requires measurements.
    """
    search = search.lower()
    if search not in {"fast", "full"} and search not in TWO_PHASE_SEARCHES:
        raise ValueError(
            f"Unknown tuning_search={search}; expected 'fast', 'full', 'mixed', or 'mixed-fast'."
        )
    if dry_run and search in TWO_PHASE_SEARCHES:
        raise ValueError(
            f"tuning_dry_run is incompatible with tuning_search={search!r}."
        )

    parser = BuildRouteExprParser(db)
    exprs = parser.parse(expression)
    if exprs is None:
        raise ValueError(f"Failed to parse tune_build_routes: {parser.error}")

    if search == "full":
        return exprs, expand_routes_full(exprs)
    # Both two-phase searches start with the same fast expansion.
    return exprs, expand_routes_fast(exprs, db)


def identify_positive_knobs(
    exprs: Sequence[BuildRouteParsedExpr],
    gpu_times: Sequence[Optional[float]],
    db: BuildRouteKnobDatabase,
    *,
    max_knobs: int = _MIXED_MAX_KNOBS,
) -> List[int]:
    """Return up to ``max_knobs`` knob indices whose one-off variants beat baseline."""
    selected = _select_top_positive_knobs(exprs, db, gpu_times, max_knobs)
    return [i for i, _ in selected]
