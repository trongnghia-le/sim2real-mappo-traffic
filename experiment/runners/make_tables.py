from __future__ import annotations

"""
make_tables.py
==============
Turn eval_compare.py summary.json files into paper-ready LaTeX (booktabs) tables.

Emits, per scenario summary:
  * a main comparison table (TABLE-4 / TABLE-5): methods x metrics, mean ± 95%CI,
    best per metric bolded, † marking p_holm < 0.05 vs the reference method;
  * an information-restriction-cost table (TABLE-6) whenever both the proxy
    reference (default 'mappo') and the 'privileged' arm are present — the
    relative degradation of the deployable proxy vs the simulator-privileged
    upper bound, per metric.

LaTeX deps: \\usepackage{booktabs}. Numbers come straight from the harness, so
re-running eval_compare and then this script keeps every table cell traceable.

Usage (from project root):
    # explicit summaries
    python experiment/runners/make_tables.py \
        --summaries results/paper1_mappo/eval_tables/n2_corridor_*/summary.json \
                    results/paper1_mappo/eval_tables/n3_grid_*/summary.json

    # auto-pick the newest summary per network under eval_tables/
    python experiment/runners/make_tables.py --auto
    # -> figures/tables/<scenario>_main.tex, <scenario>_restriction_cost.tex
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.policy_loader import MIN_SCHEMA_VERSION, is_legacy_schema_version

OUT_DIR_DEFAULT = _ROOT / "figures" / "tables"
_TS_RE = re.compile(r"(\d{8}_\d{6})")

METRIC_KEYS = (
    "mean_travel_time_s",
    "mean_waiting_time_s",
    "mean_time_loss_s",
    "p95_waiting_time_s",
    "n_trips",
)
LOWER_IS_BETTER = {
    "mean_travel_time_s": True,
    "mean_waiting_time_s": True,
    "mean_time_loss_s": True,
    "p95_waiting_time_s": True,
    "n_trips": False,
}
METRIC_HEADERS = {
    "mean_travel_time_s": "Travel (s)",
    "mean_waiting_time_s": "Waiting (s)",
    "mean_time_loss_s": "Time loss (s)",
    "p95_waiting_time_s": "P95 wait (s)",
    "n_trips": "Served",
}
METHOD_NAMES = {
    "mappo": "MAPPO (proxy)",
    "ippo": "IPPO",
    "privileged": "MAPPO (priv.)",
    "webster": "Webster",
    "actuated": "Actuated",
    "lqi": "LQI",
    "mp": "Max-pressure",
    "maxpressure": "LQI",  # backward compat for legacy summary.json
    "sotl": "SOTL",
    "fixed": "Fixed-time",
}
INSTRUMENTED_METHODS = frozenset({"actuated", "mp", "privileged"})


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _best_method(aggregates: Dict[str, dict], metric: str) -> Optional[str]:
    lib = LOWER_IS_BETTER[metric]
    best, best_val = None, None
    for method, by_metric in aggregates.items():
        v = by_metric.get(metric, {}).get("mean")
        if v is None or v != v:  # nan
            continue
        if best_val is None or (v < best_val if lib else v > best_val):
            best, best_val = method, v
    return best


def main_table_tex(summary: dict, scenario: str) -> str:
    aggregates = summary["aggregates"]
    stats = summary.get("stats", {})
    ref = summary.get("reference", "")
    methods = list(aggregates)

    col_fmt = "l" + "r" * len(METRIC_KEYS)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Controller comparison on the {_tex_escape(scenario)} scenario "
        rf"(mean $\pm$ 95\% CI; \textbf{{best}} per metric; "
        rf"$\dagger$: $p_{{\mathrm{{Holm}}}}<0.05$ vs {_tex_escape(METHOD_NAMES.get(ref, ref))}).}}",
        rf"\label{{tab:cmp_{scenario}}}",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        "Method & " + " & ".join(METRIC_HEADERS[m] for m in METRIC_KEYS) + r" \\",
        r"\midrule",
    ]

    best_per_metric = {m: _best_method(aggregates, m) for m in METRIC_KEYS}

    def _emit_row(method: str) -> str:
        cells: List[str] = [_tex_escape(METHOD_NAMES.get(method, method))]
        for metric in METRIC_KEYS:
            a = aggregates[method].get(metric, {})
            mean = a.get("mean", float("nan"))
            ci = a.get("ci95", 0.0)
            txt = f"{mean:.1f}$\\pm${ci:.1f}" if mean == mean else "--"
            if method != ref:
                p = stats.get(metric, {}).get(method, {}).get("p_holm", float("nan"))
                if p == p and p < 0.05:
                    txt += r"$\dagger$"
            if best_per_metric.get(metric) == method:
                txt = rf"\textbf{{{txt}}}"
            cells.append(txt)
        return " & ".join(cells) + r" \\"

    camera_methods = [m for m in methods if m not in INSTRUMENTED_METHODS]
    inst_methods = [m for m in methods if m in INSTRUMENTED_METHODS]
    n_cols = 1 + len(METRIC_KEYS)

    if camera_methods and inst_methods:
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\emph{{Camera-deployable}}}} \\")
        for method in camera_methods:
            lines.append(_emit_row(method))
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\emph{{Instrumented references}}}} \\")
        for method in inst_methods:
            lines.append(_emit_row(method))
    else:
        for method in methods:
            lines.append(_emit_row(method))

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def restriction_cost_table_tex(summary: dict, scenario: str,
                               proxy: str = "mappo", priv: str = "privileged") -> Optional[str]:
    aggregates = summary["aggregates"]
    if proxy not in aggregates or priv not in aggregates:
        return None

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Information-restriction cost on {_tex_escape(scenario)}: "
        rf"deployable proxy vs.\ simulator-privileged upper bound.}}",
        rf"\label{{tab:restriction_{scenario}}}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Metric & Privileged & Proxy & Cost \\",
        r"\midrule",
    ]
    for metric in METRIC_KEYS:
        pv = aggregates[priv].get(metric, {}).get("mean", float("nan"))
        px = aggregates[proxy].get(metric, {}).get("mean", float("nan"))
        if pv != pv or px != px or pv == 0:
            cost = float("nan")
        else:
            # cost = relative degradation of proxy vs privileged upper bound
            direction = 1.0 if LOWER_IS_BETTER[metric] else -1.0
            cost = direction * (px - pv) / abs(pv) * 100.0
        cost_txt = f"{cost:+.1f}\\%" if cost == cost else "--"
        lines.append(
            f"{METRIC_HEADERS[metric]} & {pv:.1f} & {px:.1f} & {cost_txt} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def emissions_table_tex(summary: dict, scenario: str) -> Optional[str]:
    """TABLE-10: post-hoc CO2/fuel per episode (only if --emissions was run)."""
    aggregates = summary["aggregates"]
    keys = [("total_co2_mg", "CO2 (mg/ep)"), ("total_fuel_mg", "Fuel (mg/ep)")]
    # skip entirely if no method has finite emission data
    has = any(
        aggregates[m].get(k, {}).get("mean", float("nan")) == aggregates[m].get(k, {}).get("mean", float("nan"))
        for m in aggregates for k, _ in keys
    )
    if not has:
        return None
    lines = [
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Post-hoc emissions on {_tex_escape(scenario)} "
        rf"(mean $\pm$ 95\% CI; never used in the reward).}}",
        rf"\label{{tab:emissions_{scenario}}}",
        r"\begin{tabular}{lrr}", r"\toprule",
        "Method & " + " & ".join(lbl for _, lbl in keys) + r" \\", r"\midrule",
    ]
    for method in aggregates:
        cells = [_tex_escape(METHOD_NAMES.get(method, method))]
        for k, _ in keys:
            a = aggregates[method].get(k, {})
            mean = a.get("mean", float("nan"))
            cells.append(f"{mean:.0f}$\\pm${a.get('ci95', 0.0):.0f}" if mean == mean else "--")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _summary_rank_key(summ: Path, data: dict) -> Tuple[int, int, str, str]:
    ver = str(data.get("schema_version") or "")
    is_current = 1 if (ver and not is_legacy_schema_version(ver, MIN_SCHEMA_VERSION)) else 0
    m = _TS_RE.search(summ.parent.name)
    has_ts = 1 if m else 0
    ts_str = m.group(1) if m else ""
    return (is_current, has_ts, ts_str, summ.parent.name)


def discover_auto(eval_dir: Optional[Path] = None) -> List[Path]:
    """Newest summary.json per network under ``eval_dir`` (default: eval_tables/)."""
    base = Path(eval_dir) if eval_dir is not None else (_ROOT / "results" / "paper1_mappo" / "eval_tables")
    if not base.exists():
        return []
    by_net: Dict[str, Tuple[Tuple[int, int, str, str], Path]] = {}
    for summ in sorted(base.glob("*/summary.json")):
        try:
            data = json.loads(summ.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        scen = data.get("scenario", summ.parent.name)
        rk = _summary_rank_key(summ, data)
        if scen not in by_net or rk > by_net[scen][0]:
            by_net[scen] = (rk, summ)
    return [p for _, p in by_net.values()]


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries", nargs="*", default=None,
                   help="summary.json paths (globs allowed)")
    p.add_argument("--auto", action="store_true",
                   help="auto-pick newest summary per network under eval_tables/")
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    args = p.parse_args()

    paths: List[Path] = []
    if args.auto:
        paths = discover_auto()
    if args.summaries:
        for pat in args.summaries:
            paths.extend(Path(x) for x in glob.glob(pat))
    paths = [p for p in dict.fromkeys(paths) if p.exists()]
    if not paths:
        sys.exit("[make_tables] no summary.json found (use --auto or --summaries)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for sp in paths:
        summary = json.loads(sp.read_text(encoding="utf-8"))
        scenario = summary.get("scenario", sp.parent.name)
        main_tex = main_table_tex(summary, scenario)
        (out_dir / f"{scenario}_main.tex").write_text(main_tex, encoding="utf-8")
        print(f"[make_tables] wrote {out_dir / (scenario + '_main.tex')}")

        rc = restriction_cost_table_tex(summary, scenario)
        if rc:
            (out_dir / f"{scenario}_restriction_cost.tex").write_text(rc, encoding="utf-8")
            print(f"[make_tables] wrote {out_dir / (scenario + '_restriction_cost.tex')}")
        else:
            print(f"[make_tables] {scenario}: no proxy+privileged pair → skip restriction-cost")

        em = emissions_table_tex(summary, scenario)
        if em:
            (out_dir / f"{scenario}_emissions.tex").write_text(em, encoding="utf-8")
            print(f"[make_tables] wrote {out_dir / (scenario + '_emissions.tex')}")


if __name__ == "__main__":
    main()
