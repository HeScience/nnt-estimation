"""Scorecard — metric computation for NNT AutoResearch.

IMMUTABLE — the optimization loop cannot modify this file.

Computes: ARR error, bias, limits of agreement, CCC, coherence gap,
baseline risk error, RR error, within-CI rate.

Pure functions. No I/O, no LLM calls, no side effects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class StrategyMetrics:
    """Metrics for one prompt strategy on a set of pairs."""

    strategy: str
    n_pairs: int = 0
    n_valid: int = 0  # parseable responses
    n_failed: int = 0  # attempted but failed to parse

    # ARR-scale metrics (decimal, not percent)
    arr_errors: list[float] = field(default_factory=list)  # |est - ref|
    arr_diffs: list[float] = field(default_factory=list)  # est - ref (signed)
    arr_estimates: list[float] = field(default_factory=list)
    arr_references: list[float] = field(default_factory=list)

    # Decomposed-only
    baseline_risk_errors: list[float] = field(default_factory=list)
    baseline_risk_diffs: list[float] = field(default_factory=list)
    rr_errors: list[float] = field(default_factory=list)
    rr_diffs: list[float] = field(default_factory=list)

    # CI-based
    within_ci_count: int = 0
    ci_eligible_count: int = 0

    @property
    def valid_rate(self) -> float:
        return self.n_valid / self.n_pairs if self.n_pairs > 0 else 0.0

    @property
    def mean_arr_error(self) -> float:
        return (
            sum(self.arr_errors) / len(self.arr_errors)
            if self.arr_errors
            else float("inf")
        )

    @property
    def arr_bias(self) -> float:
        return (
            sum(self.arr_diffs) / len(self.arr_diffs) if self.arr_diffs else 0.0
        )

    @property
    def arr_sd(self) -> float:
        if len(self.arr_diffs) < 2:
            return float("inf")
        mean = self.arr_bias
        return math.sqrt(
            sum((d - mean) ** 2 for d in self.arr_diffs)
            / (len(self.arr_diffs) - 1)
        )

    @property
    def arr_loa_lower(self) -> float:
        return self.arr_bias - 1.96 * self.arr_sd

    @property
    def arr_loa_upper(self) -> float:
        return self.arr_bias + 1.96 * self.arr_sd

    @property
    def loa_width(self) -> float:
        return self.arr_loa_upper - self.arr_loa_lower

    @property
    def mean_baseline_risk_error(self) -> float:
        return (
            sum(self.baseline_risk_errors) / len(self.baseline_risk_errors)
            if self.baseline_risk_errors
            else float("nan")
        )

    @property
    def baseline_risk_bias(self) -> float:
        return (
            sum(self.baseline_risk_diffs) / len(self.baseline_risk_diffs)
            if self.baseline_risk_diffs
            else float("nan")
        )

    @property
    def mean_rr_error(self) -> float:
        return (
            sum(self.rr_errors) / len(self.rr_errors)
            if self.rr_errors
            else float("nan")
        )

    @property
    def within_ci_rate(self) -> float:
        return (
            self.within_ci_count / self.ci_eligible_count
            if self.ci_eligible_count > 0
            else float("nan")
        )

    @property
    def ccc(self) -> float:
        return lins_ccc(self.arr_estimates, self.arr_references)


def lins_ccc(x: list[float], y: list[float]) -> float:
    """Lin's Concordance Correlation Coefficient."""
    n = len(x)
    if n < 3:
        return float("nan")
    mx = sum(x) / n
    my = sum(y) / n
    sx2 = sum((xi - mx) ** 2 for xi in x) / (n - 1)
    sy2 = sum((yi - my) ** 2 for yi in y) / (n - 1)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1)
    denom = sx2 + sy2 + (mx - my) ** 2
    if denom == 0:
        return float("nan")
    return 2 * sxy / denom


@dataclass
class Scorecard:
    """Full scorecard for one experiment."""

    run_id: str
    strategies: dict[str, StrategyMetrics] = field(default_factory=dict)
    coherence_gap: float = float("nan")
    cost_usd: float = 0.0

    def strategy_improvement(self, strategy: str) -> float:
        """Relative improvement of a strategy vs direct_nnt baseline."""
        baseline = self.strategies.get("direct_nnt")
        target = self.strategies.get(strategy)
        if not baseline or not target or baseline.mean_arr_error == 0:
            return float("nan")
        return (
            baseline.mean_arr_error - target.mean_arr_error
        ) / baseline.mean_arr_error

    def passes_gates(self) -> tuple[bool, list[str]]:
        """Check blocking gates. Returns (pass, list of failures)."""
        failures = []
        for name, sm in self.strategies.items():
            if sm.valid_rate < 0.90:
                failures.append(
                    f"{name}: valid_rate {sm.valid_rate:.2f} < 0.90"
                )
            total_responded = sm.n_valid + sm.n_failed
            coverage = total_responded / sm.n_pairs if sm.n_pairs > 0 else 0
            if coverage < 0.95:
                failures.append(f"{name}: coverage {coverage:.2f} < 0.95")
        if self.cost_usd > 5.0:
            failures.append(f"cost ${self.cost_usd:.2f} > $5.00")
        return (len(failures) == 0, failures)

    def to_dict(self) -> dict:
        """Serialize for results.tsv and JSON output."""
        d: dict = {
            "run_id": self.run_id,
            "cost_usd": round(self.cost_usd, 4),
            "coherence_gap": (
                round(self.coherence_gap, 6)
                if not math.isnan(self.coherence_gap)
                else None
            ),
        }
        for name, sm in self.strategies.items():
            p = name
            d[f"{p}_n_pairs"] = sm.n_pairs
            d[f"{p}_n_valid"] = sm.n_valid
            d[f"{p}_valid_rate"] = round(sm.valid_rate, 4)
            d[f"{p}_mean_arr_error"] = round(sm.mean_arr_error, 6)
            d[f"{p}_arr_bias"] = round(sm.arr_bias, 6)
            d[f"{p}_arr_sd"] = round(sm.arr_sd, 6)
            d[f"{p}_loa_width"] = round(sm.loa_width, 6)
            d[f"{p}_ccc"] = (
                round(sm.ccc, 4) if not math.isnan(sm.ccc) else None
            )
            d[f"{p}_within_ci_rate"] = (
                round(sm.within_ci_rate, 4)
                if not math.isnan(sm.within_ci_rate)
                else None
            )
            # Decomposed-only
            if name == "decomposed":
                d[f"{p}_mean_ber_error"] = (
                    round(sm.mean_baseline_risk_error, 6)
                    if not math.isnan(sm.mean_baseline_risk_error)
                    else None
                )
                d[f"{p}_ber_bias"] = (
                    round(sm.baseline_risk_bias, 6)
                    if not math.isnan(sm.baseline_risk_bias)
                    else None
                )
                d[f"{p}_mean_rr_error"] = (
                    round(sm.mean_rr_error, 6)
                    if not math.isnan(sm.mean_rr_error)
                    else None
                )
        # Strategy improvement
        for s in ["direct_arr", "decomposed"]:
            imp = self.strategy_improvement(s)
            d[f"{s}_improvement"] = (
                round(imp, 4) if not math.isnan(imp) else None
            )
        passed, failures = self.passes_gates()
        d["gates_passed"] = passed
        d["gate_failures"] = failures
        return d


def compute_coherence_gap(
    direct_nnt_arrs: dict[int, float],
    decomposed_arrs: dict[int, float],
) -> float:
    """Compute mean |ARR_directNNT - ARR_decomposed| for shared pairs."""
    shared = set(direct_nnt_arrs.keys()) & set(decomposed_arrs.keys())
    if not shared:
        return float("nan")
    gaps = [
        abs(direct_nnt_arrs[pid] - decomposed_arrs[pid]) for pid in shared
    ]
    return sum(gaps) / len(gaps)
