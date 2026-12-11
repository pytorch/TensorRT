"""Build-route expression parsing and expansion (trtexec sampleTuning parity)."""

from __future__ import annotations

import bisect
import json
import math
import re
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union, overload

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


def _sequence_total_routes(seq: Sequence[str]) -> int:
    total = getattr(seq, "total_routes", None)
    return int(total) if total is not None else len(seq)


def _normalize_slice(
    start: Optional[int], stop: Optional[int], step: Optional[int], length: int
) -> Tuple[int, int, int]:
    """Normalize slice bounds using arbitrary-precision Python ints."""
    if step == 0:
        raise ValueError("slice step cannot be zero")
    step_val = 1 if step is None else step
    if step_val > 0:
        lo = 0 if start is None else (start + length if start < 0 else start)
        lo = max(0, min(lo, length))
        hi = length if stop is None else (stop + length if stop < 0 else stop)
        hi = max(0, min(hi, length))
        count = max(0, (hi - lo + step_val - 1) // step_val)
    else:
        lo = (length - 1) if start is None else (start + length if start < 0 else start)
        lo = max(-1, min(lo, length - 1))
        hi = -1 if stop is None else (stop + length if stop < 0 else stop)
        hi = max(-1, min(hi, length - 1))
        neg_step = -step_val
        count = max(0, (lo - hi + neg_step - 1) // neg_step)
    return lo, step_val, count


class BuildRouteSequence(Sequence[str]):
    """Memory-efficient lazy sequence that computes route strings by index on demand.

    Matches ``trtexec`` ``ISearchStrategy::getBuildRouteAtIndex``: instead of
    materializing all route strings upfront into a ``List[str]``, stores only parsed
    knob metadata and computes the concrete route string for ``index`` when accessed.
    ``total_routes`` returns an arbitrary-precision ``int`` (analogous to ``trtexec``
    ``BigInt``), supporting search spaces larger than ``sys.maxsize``.
    """

    _total_routes: int

    @property
    def total_routes(self) -> int:
        return self._total_routes

    @abstractmethod
    def _route_at(self, index: int) -> str:
        """Return the concrete route string for ``0 <= index < self._total_routes``."""

    def get_route_at_index(self, index: int) -> str:
        """Compute the route string at zero-based ``index`` without full expansion."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"route index must be an int, not {type(index).__name__}")
        if index < 0 or index >= self._total_routes:
            raise IndexError(
                f"build route index {index} out of range for total_routes={self._total_routes}"
            )
        return self._route_at(index)

    def __bool__(self) -> bool:
        return self._total_routes > 0

    def __len__(self) -> int:
        return self._total_routes

    @overload
    def __getitem__(self, index: int) -> str: ...

    @overload
    def __getitem__(self, index: slice) -> BuildRouteSequence: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[str, BuildRouteSequence]:
        if isinstance(index, slice):
            start_idx, step_val, count = _normalize_slice(
                index.start, index.stop, index.step, self._total_routes
            )
            if count == 0:
                return _EMPTY_ROUTES
            return _SlicedRouteSequence(self, start_idx, step_val, count)
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                f"route indices must be integers or slices, not {type(index).__name__}"
            )
        if index < 0:
            index += self._total_routes
        if index < 0 or index >= self._total_routes:
            raise IndexError("build route index out of range")
        return self._route_at(index)

    def __iter__(self) -> Iterator[str]:
        i = 0
        total = self._total_routes
        while i < total:
            yield self._route_at(i)
            i += 1

    def __reversed__(self) -> Iterator[str]:
        i = self._total_routes - 1
        while i >= 0:
            yield self._route_at(i)
            i -= 1

    def __add__(self, other: Sequence[str]) -> BuildRouteSequence:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        other_total = _sequence_total_routes(other)
        if self._total_routes == 0 and isinstance(other, BuildRouteSequence):
            return other
        if other_total == 0:
            return self
        return _ConcatRouteSequence(self, other)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, BuildRouteSequence):
            if self._total_routes != other._total_routes:
                return False
            return all(a == b for a, b in zip(self, other))
        if isinstance(other, list):
            if self._total_routes != len(other):
                return False
            return all(a == b for a, b in zip(self, other))
        return NotImplemented

    def __repr__(self) -> str:
        if self._total_routes <= 8:
            return f"{type(self).__name__}({list(self)!r})"
        return f"{type(self).__name__}(total_routes={self._total_routes})"


class _EmptyRouteSequence(BuildRouteSequence):
    def __init__(self) -> None:
        self._total_routes = 0

    def _route_at(self, index: int) -> str:
        raise IndexError("build route index out of range")


_EMPTY_ROUTES: BuildRouteSequence = _EmptyRouteSequence()


class _SlicedRouteSequence(BuildRouteSequence):
    def __init__(
        self, base: BuildRouteSequence, start: int, step: int, count: int
    ) -> None:
        self._base = base
        self._start = start
        self._step = step
        self._total_routes = count

    def _route_at(self, index: int) -> str:
        return self._base._route_at(self._start + index * self._step)


class _ConcatRouteSequence(BuildRouteSequence):
    def __init__(self, left: Sequence[str], right: Sequence[str]) -> None:
        self._left = left
        self._right = right
        self._left_total = _sequence_total_routes(left)
        self._total_routes = self._left_total + _sequence_total_routes(right)

    def _route_at(self, index: int) -> str:
        if index < self._left_total:
            if isinstance(self._left, BuildRouteSequence):
                return self._left._route_at(index)
            return self._left[index]
        right_idx = index - self._left_total
        if isinstance(self._right, BuildRouteSequence):
            return self._right._route_at(right_idx)
        return self._right[right_idx]


class _ExhaustiveRouteSequence(BuildRouteSequence):
    """Mixed-radix Cartesian product by index (``trtexec`` ``getExhaustiveBuildRoute``)."""

    def __init__(
        self, names: Tuple[str, ...], domains: Tuple[Tuple[str, ...], ...]
    ) -> None:
        self._names = names
        self._domains = domains
        if not names or any(not d for d in domains):
            self._total_routes = 0
        else:
            self._total_routes = math.prod(len(d) for d in domains)

    def _route_at(self, index: int) -> str:
        remaining = index
        n = len(self._domains)
        chosen = [""] * n
        # Rightmost knob varies fastest, matching trtexec getExhaustiveBuildRoute.
        for i in range(n - 1, -1, -1):
            candidates = self._domains[i]
            remaining, rem = divmod(remaining, len(candidates))
            chosen[i] = candidates[rem]
        return _route_from_assignment(self._names, chosen)


class _FastRouteSequence(BuildRouteSequence):
    """Baseline + one-knob-at-a-time variants by index (``trtexec`` ``FastSearch``)."""

    def __init__(
        self, exprs: Sequence[BuildRouteParsedExpr], db: BuildRouteKnobDatabase
    ) -> None:
        self._names: Tuple[str, ...] = tuple(e.knob_name for e in exprs)
        self._defaults: Tuple[str, ...] = tuple(_baseline_values(exprs, db))
        groups: List[Tuple[int, Tuple[str, ...]]] = []
        offsets: List[int] = []
        running = 0
        for i in range(len(exprs) - 1, -1, -1):
            e = exprs[i]
            if e.is_fixed:
                continue
            non_defaults = tuple(v for v in e.values if v != self._defaults[i])
            if non_defaults:
                offsets.append(running)
                groups.append((i, non_defaults))
                running += len(non_defaults)
        self._groups: Tuple[Tuple[int, Tuple[str, ...]], ...] = tuple(groups)
        self._offsets: Tuple[int, ...] = tuple(offsets)
        self._total_routes = (1 + running) if exprs else 0

    def _route_at(self, index: int) -> str:
        if index == 0:
            return _route_from_assignment(self._names, self._defaults)
        variant_idx = index - 1
        group_pos = bisect.bisect_right(self._offsets, variant_idx) - 1
        knob_idx, non_defaults = self._groups[group_pos]
        combo = list(self._defaults)
        combo[knob_idx] = non_defaults[variant_idx - self._offsets[group_pos]]
        return _route_from_assignment(self._names, combo)


class _MixedFastRouteSequence(BuildRouteSequence):
    """Multi-knob bitmask subsets by index (``trtexec`` ``MixedFastSearch``)."""

    def __init__(
        self,
        names: Tuple[str, ...],
        defaults: Tuple[str, ...],
        selected: Tuple[Tuple[int, str], ...],
    ) -> None:
        self._names = names
        self._defaults = defaults
        self._selected = selected
        k = len(selected)
        self._total_routes = ((1 << k) - 1 - k) if k >= 2 else 0

    def _route_at(self, index: int) -> str:
        k = len(self._selected)
        remaining = index
        chosen_mask = 0
        # Start with all selected values enabled, then descend through masks,
        # skipping 0-knob and 1-knob subsets (already evaluated in phase 1).
        for mask in range((1 << k) - 1, 0, -1):
            if (mask & (mask - 1)) == 0:
                continue
            if remaining == 0:
                chosen_mask = mask
                break
            remaining -= 1
        combo = list(self._defaults)
        for bit_pos, (knob_idx, value) in enumerate(self._selected):
            if chosen_mask & (1 << (k - 1 - bit_pos)):
                combo[knob_idx] = value
        return _route_from_assignment(self._names, combo)


def expand_routes_full(exprs: Sequence[BuildRouteParsedExpr]) -> BuildRouteSequence:
    """Lazy Cartesian product over variable knobs (trtexec ``full``)."""
    if not exprs:
        return _EMPTY_ROUTES
    names = tuple(e.knob_name for e in exprs)
    domains = tuple(tuple(e.values) for e in exprs)
    return _ExhaustiveRouteSequence(names, domains)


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
    exprs: Sequence[BuildRouteParsedExpr], defaults: Sequence[str]
) -> Iterator[Tuple[int, str]]:
    """Yield ``(knob_index, value)`` one-knob variants in trtexec FastSearch order."""
    for i in range(len(exprs) - 1, -1, -1):
        e = exprs[i]
        if e.is_fixed:
            continue
        for val in e.values:
            if val == defaults[i]:
                continue
            yield i, val


def expand_routes_fast(
    exprs: Sequence[BuildRouteParsedExpr], db: BuildRouteKnobDatabase
) -> BuildRouteSequence:
    """Lazy baseline (defaults) + one-knob-at-a-time variants (trtexec ``fast``)."""
    if not exprs:
        return _EMPTY_ROUTES
    return _FastRouteSequence(exprs, db)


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

    defaults = _baseline_values(exprs, db)
    best_by_knob: Dict[int, Tuple[float, str]] = {}
    for (i, value), latency in zip(_iter_fast_variants(exprs, defaults), gpu_times[1:]):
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
) -> BuildRouteSequence:
    """Lazy exhaustive sweep over knobs that improved latency in the fast phase."""
    positive = set(positive_knob_indices)
    if len(positive) < 2 or not exprs:
        return _EMPTY_ROUTES

    names = tuple(e.knob_name for e in exprs)
    defaults = _baseline_values(exprs, db)
    domains = tuple(
        (defaults[i],) if (e.is_fixed or i not in positive) else tuple(e.values)
        for i, e in enumerate(exprs)
    )
    return _ExhaustiveRouteSequence(names, domains)


def expand_routes_mixed_fast(
    exprs: Sequence[BuildRouteParsedExpr],
    db: BuildRouteKnobDatabase,
    gpu_times: Sequence[Optional[float]],
) -> BuildRouteSequence:
    """Lazy phase-two routes using the best values of up to seven improving knobs."""
    selected = tuple(
        _select_top_positive_knobs(exprs, db, gpu_times, _MIXED_FAST_MAX_KNOBS)
    )
    if len(selected) < 2:
        return _EMPTY_ROUTES

    names = tuple(e.knob_name for e in exprs)
    defaults = tuple(_baseline_values(exprs, db))
    return _MixedFastRouteSequence(names, defaults, selected)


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
) -> Tuple[List[BuildRouteParsedExpr], BuildRouteSequence]:
    """Parse and lazily prepare a tuning expression for index-based route lookup.

    Returns:
        (parsed_exprs, lazy_routes). For ``mixed`` and ``mixed-fast``, only the
        fast phase is returned here; the second phase requires measurements.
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
