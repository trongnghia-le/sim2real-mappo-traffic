from __future__ import annotations

"""
generate_ood_scenarios.py  (paper VI-D)
=======================================
Out-of-distribution evaluation scenarios for the scaled networks (n2_corridor,
n3_grid). Policies are TRAINED on the within-episode trapezoid demand
(generate_demand.py); here we build HELD-OUT distributions to probe
generalization:

  1. Uniform-rate demand at three levels (held-out vs the trapezoid shape):
        low    0.40 veh/s   medium 0.83 veh/s   high 1.67 veh/s   (N1 scale)
     + asymmetric: medium rate with origins skewed to half the fringe (directional).
        -> demand_ood_<profile>.rou.xml + sumo_config_ood_<profile>.sumocfg

  2. Motorcycle-share sweep {50, 73, 90}% (the formal sensitivity defense of the
     central 73% mix; 73 = the training value, regenerated for symmetry). Other
     classes keep their original proportions, rescaled to fill 1 - moto.
        -> vtypes_moto<pct>.add.xml + demand_moto<pct>.rou.xml
           + sumo_config_moto<pct>.sumocfg
        (each mix is re-routed from demand_eval.trips.xml with its own vtypes;
         reusing demand_eval.rou.xml would freeze the 73% per-vehicle types)

Rates scale by n_entries/6 like generate_demand (per-approach load parity).
Routing uses duarouter when available, else trips-as-routes (SUMO online routing).

Run (after generate_networks.py + generate_demand.py):
    python scripts/generate_ood_scenarios.py                       # n2 + n3
    python scripts/generate_ood_scenarios.py --network n3_grid

Evaluate (per scenario), e.g.:
    python experiment/runners/eval_compare.py \
        --sumo-cfg sumo_configs/networks/n3_grid/sumo_config_ood_high.sumocfg \
        --lane-groups sumo_configs/networks/n3_grid/lane_groups.json \
        --checkpoint <campaign>/models/n3_grid_mappo_proxy_seed* \
        --methods mappo webster actuated maxpressure sotl fixed
    # moto sweep (learned + env-path baselines; actuated uses the cfg's mix):
    python experiment/runners/eval_compare.py \
        --sumo-cfg sumo_configs/networks/n3_grid/sumo_config_moto90.sumocfg \
        --lane-groups sumo_configs/networks/n3_grid/lane_groups.json \
        --checkpoint <...> --methods mappo webster maxpressure sotl fixed
"""

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment.baselines.webster import DEFAULT_PCU
from scripts.generate_demand import (  # reuse the proven helpers
    EPISODE_SECONDS, N1_REFERENCE_ENTRIES, NETWORK_SCALE_OVERRIDES,
    find_entries_exits, sample_departures, trapezoid_profile,
    write_trips, route_with_duarouter,
)

NETWORKS_DIR = ROOT / "sumo_configs" / "networks"
SUPPORTED_OOD_NETWORKS = ("n2_corridor", "n3_grid", "n4_irregular")

# (profile -> (rate veh/s at N1 scale, asymmetric?))
OOD_PROFILES = {
    "low": (0.40, False),
    "medium": (0.83, False),
    "high": (1.67, False),
    "asymmetric": (0.83, True),
}
# deterministic per-profile seed offset (NOT hash() — that is per-process random)
_PROFILE_SEED_OFFSET = {"low": 11, "medium": 22, "high": 33, "asymmetric": 44}
MOTO_PCTS = (50, 73, 90)
BASE_OTHER = {"car": 0.17, "truck": 0.07, "bus": 0.03}  # sum 0.27 at 73% moto


def _write_cfg(cfg_path: Path, route_file: str, vtypes_file: str) -> None:
    cfg_path.write_text(
        "<configuration>\n"
        "    <input>\n"
        '        <net-file value="intersections.net.xml"/>\n'
        f'        <route-files value="{route_file}"/>\n'
        f'        <additional-files value="{vtypes_file}"/>\n'
        "    </input>\n"
        "    <processing>\n"
        '        <time-to-teleport value="-1"/> <lateral-resolution value="0.4"/>\n'
        "    </processing>\n"
        "</configuration>\n",
        encoding="utf-8",
    )


def _const_knots(rate: float) -> List[Tuple[float, float]]:
    return [(0.0, rate), (float(EPISODE_SECONDS), rate)]


def _resolve_scale(name: str, n_entries: int, scale_arg: str) -> float:
    if scale_arg == "auto":
        return float(NETWORK_SCALE_OVERRIDES.get(name, n_entries / N1_REFERENCE_ENTRIES))
    return float(scale_arg)


def gen_ood_demand(name: str, seed: int, scale_arg: str) -> None:
    net_dir = NETWORKS_DIR / name
    net_path = net_dir / "intersections.net.xml"
    vtypes_path = net_dir / "vtypes.add.xml"
    if not net_path.exists():
        raise FileNotFoundError(f"{net_path} — run generate_networks.py first")

    entries, exits = find_entries_exits(net_path)
    scale = _resolve_scale(name, len(entries), scale_arg)
    print(f"\n=== {name} OOD demand (entries={len(entries)} scale={scale:.2f}) ===")

    for profile, (rate, asym) in OOD_PROFILES.items():
        # eval-distinct seed per profile (held-out from training's seed+1000)
        prof_seed = seed + 2000 + _PROFILE_SEED_OFFSET[profile]
        rng = np.random.default_rng(prof_seed)
        departs = sample_departures(_const_knots(rate), scale, EPISODE_SECONDS, rng)

        # asymmetric: skew origins to half the fringe by repeating them (weighted pick)
        origins: Sequence = entries
        if asym:
            half = max(1, len(entries) // 2)
            origins = list(entries[:half]) * 3 + list(entries[half:])

        trips = net_dir / f"demand_ood_{profile}.trips.xml"
        rou = net_dir / f"demand_ood_{profile}.rou.xml"
        n = write_trips(trips, departs, origins, exits, rng, id_prefix=f"ood_{profile}_")
        if not route_with_duarouter(net_path, trips, vtypes_path, rou, prof_seed):
            shutil.copyfile(trips, rou)
            print(f"  [WARN] {profile}: duarouter unavailable — trips-as-routes")
        _write_cfg(net_dir / f"sumo_config_ood_{profile}.sumocfg",
                   f"demand_ood_{profile}.rou.xml", "vtypes.add.xml")
        print(f"  [OK] ood_{profile}: {n} veh (rate {rate*scale:.2f} veh/s{' ASYM' if asym else ''})")


def compute_moto_probs(pct: int) -> Dict[str, float]:
    other_sum = sum(BASE_OTHER.values())
    moto = pct / 100.0
    rest = max(1.0 - moto, 0.0)
    scale = rest / other_sum if other_sum > 0 else 0.0
    return {"moto": moto, **{k: v * scale for k, v in BASE_OTHER.items()}}


def mean_pcu_per_vehicle(
    probs: Mapping[str, float],
    pcu: Mapping[str, float] = DEFAULT_PCU,
) -> float:
    return float(sum(float(probs[k]) * float(pcu[k]) for k in probs))


def _write_moto_vtypes(
    base_vtypes: Path,
    out_vtypes: Path,
    probs: Mapping[str, float],
) -> None:
    tree = ET.parse(base_vtypes)
    for vt in tree.getroot().iter("vType"):
        vid = vt.get("id")
        if vid in probs:
            vt.set("probability", f"{probs[vid]:.4f}")
    tree.write(out_vtypes, encoding="utf-8", xml_declaration=False)


def gen_moto_sweep(name: str, seed: int = 42) -> None:
    net_dir = NETWORKS_DIR / name
    net_path = net_dir / "intersections.net.xml"
    base_vtypes = net_dir / "vtypes.add.xml"
    if not base_vtypes.exists():
        raise FileNotFoundError(f"{base_vtypes} missing")
    trips = net_dir / "demand_eval.trips.xml"
    if not trips.exists():
        trips = net_dir / "demand_train.trips.xml"
    if not trips.exists():
        raise FileNotFoundError(
            f"{net_dir}/demand_eval.trips.xml (and demand_train fallback) missing — "
            "the moto sweep re-routes from trips; pull the committed trips file or "
            "run generate_demand.py first")
    print(f"\n=== {name} motorcycle-share sweep (trips={trips.name}) ===")

    for pct in MOTO_PCTS:
        probs = compute_moto_probs(pct)
        out_vtypes = net_dir / f"vtypes_moto{pct}.add.xml"
        _write_moto_vtypes(base_vtypes, out_vtypes, probs)

        # Each mix must be RE-ROUTED with its own vtypes: duarouter resolves the
        # type distribution into concrete per-vehicle types at routing time, so
        # pointing the cfg at demand_eval.rou.xml (pre-2026-07-06 behavior) froze
        # the 73% mix regardless of which vtypes file the cfg loaded. Departures
        # and OD pairs stay identical across mixes (same trips file).
        rou = net_dir / f"demand_moto{pct}.rou.xml"
        if not route_with_duarouter(net_path, trips, out_vtypes, rou, seed + 3000 + pct):
            # trips keep type="mixed_traffic", so SUMO samples the mix at load time
            shutil.copyfile(trips, rou)
            print(f"  [WARN] moto{pct}: duarouter unavailable — trips-as-routes")
        _write_cfg(net_dir / f"sumo_config_moto{pct}.sumocfg",
                   f"demand_moto{pct}.rou.xml", f"vtypes_moto{pct}.add.xml")
        print(f"  [OK] moto{pct}: probs=" +
              " ".join(f"{k}={v:.3f}" for k, v in probs.items()))


def gen_moto_pcu_sweep(
    name: str,
    seed: int = 42,
    scale_arg: str = "auto",
    rates: Tuple[float, float, float] = (0.40, 0.83, 1.67),
) -> None:
    """Motorcycle-share sweep holding expected PCU demand constant across {50,73,90}%."""
    net_dir = NETWORKS_DIR / name
    net_path = net_dir / "intersections.net.xml"
    base_vtypes = net_dir / "vtypes.add.xml"
    if not net_path.exists():
        raise FileNotFoundError(f"{net_path} — run generate_networks.py first")
    if not base_vtypes.exists():
        raise FileNotFoundError(f"{base_vtypes} missing")

    entries, exits = find_entries_exits(net_path)
    base_scale = _resolve_scale(name, len(entries), scale_arg)
    ref_pcu = mean_pcu_per_vehicle(compute_moto_probs(73))
    knots = trapezoid_profile(low=rates[0], peak=rates[2], medium=rates[1])
    print(f"\n=== {name} constant-PCU motorcycle-share sweep (ref_pcu={ref_pcu:.3f} PCU/veh) ===")

    for pct in MOTO_PCTS:
        probs = compute_moto_probs(pct)
        mix_pcu = mean_pcu_per_vehicle(probs)
        pcu_factor = ref_pcu / mix_pcu
        eff_scale = base_scale * pcu_factor

        out_vtypes = net_dir / f"vtypes_moto{pct}.add.xml"
        _write_moto_vtypes(base_vtypes, out_vtypes, probs)

        rng = np.random.default_rng(seed + 4000 + pct)
        departs = sample_departures(knots, eff_scale, EPISODE_SECONDS, rng)
        trips = net_dir / f"demand_moto{pct}_constpcu.trips.xml"
        rou = net_dir / f"demand_moto{pct}_constpcu.rou.xml"
        n = write_trips(trips, departs, entries, exits, rng, id_prefix=f"moto{pct}_pcu_")
        if not route_with_duarouter(net_path, trips, out_vtypes, rou, seed + 4500 + pct):
            shutil.copyfile(trips, rou)
            print(f"  [WARN] moto{pct}_constpcu: duarouter unavailable — trips-as-routes")
        _write_cfg(
            net_dir / f"sumo_config_moto{pct}_constpcu.sumocfg",
            f"demand_moto{pct}_constpcu.rou.xml",
            f"vtypes_moto{pct}.add.xml",
        )
        print(
            f"  [OK] moto{pct}_constpcu: {n} veh (mix_pcu={mix_pcu:.3f}, "
            f"pcu_factor={pcu_factor:.3f}, est_pcu={n * mix_pcu:.0f})"
        )


def gen_lanebased_cfgs(name: str) -> None:
    """Write lane-based (sublane OFF) twins of the train/eval cfgs for the
    sublane-vs-lane cross-evaluation (VI-F / C4): a policy trained under
    lane-based dynamics is tested on the sublane scenario and vice versa.
    Identical to the originals but with the <lateral-resolution> element removed.
    """
    import re
    net_dir = NETWORKS_DIR / name
    print(f"\n=== {name} lane-based cfgs (sublane OFF, for cross-eval) ===")
    for base in ("sumo_config.sumocfg", "sumo_config_eval.sumocfg"):
        src = net_dir / base
        if not src.exists():
            print(f"  [skip] {base} not found")
            continue
        txt = src.read_text(encoding="utf-8")
        # drop the lateral-resolution element (disables the sublane model)
        txt = re.sub(r"<lateral-resolution[^/]*/>", "", txt)
        out = net_dir / base.replace(".sumocfg", "_lanebased.sumocfg")
        out.write_text(txt, encoding="utf-8")
        print(f"  [OK] {out.name}")


def main() -> None:
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", choices=list(SUPPORTED_OOD_NETWORKS), default=None,
                   help="default: all supported networks")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scale", default="auto")
    p.add_argument("--skip-ood", action="store_true")
    p.add_argument("--skip-moto", action="store_true")
    p.add_argument("--skip-moto-pcu", action="store_true")
    p.add_argument("--skip-lanebased", action="store_true")
    args = p.parse_args()

    targets = [args.network] if args.network else list(SUPPORTED_OOD_NETWORKS)
    for name in targets:
        if not args.skip_ood:
            gen_ood_demand(name, args.seed, args.scale)
        if not args.skip_moto:
            gen_moto_sweep(name, args.seed)
        if not args.skip_moto_pcu:
            gen_moto_pcu_sweep(name, args.seed, args.scale)
        if not args.skip_lanebased:
            gen_lanebased_cfgs(name)
    print("\nDone. Evaluate each generated sumo_config_*.sumocfg with eval_compare "
          "(--sumo-cfg ... --lane-groups ...). See docstring for examples.")


if __name__ == "__main__":
    main()
