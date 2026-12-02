"""
tests/test_post_campaign_fixes.py
=================================
Unit tests for post-review campaign and post-processing fixes:
1. SensingNoiseModel handles 30-dim upstream_phase_obs & no_pressure_feature ablations.
2. eval_noise_robustness supports 30-dim n2_corridor checkpoints, enforces schema >= 1.3.0,
   and tags outputs per network/job so multi-network sweeps never collide.
3. latest_campaign / discover_campaign auto-discover non-'campaign_*' dirs like 'revision130'.
4. Summary discovery ranks schema >= 1.3.0 timestamped evals above legacy 'n3_grid_MERGED',
   and fig_noise splits per-network sweeps while filtering out legacy sweeps.
5. generate_ood_scenarios supports n4_irregular, NETWORK_SCALE_OVERRIDES, and constant-PCU
   motorcycle-share sweeps.
6. paired_hierarchical_bootstrap cancels shared route-seed variance and pairs checkpoints
   against deterministic baselines on common route scenarios.
"""
from __future__ import annotations

import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiment.plots import campaign_figures
from experiment.runners import eval_compare, eval_noise_robustness, make_tables
from experiment.runners.train_ppo import Actor, RunningMeanStd
from scripts import build_paper_artifacts, generate_ood_scenarios, generate_summary_stats
from src.traffic_env.components.obs_noise import NoiseConfig, SensingNoiseModel
from src.traffic_env.config import (
    DEFAULT_TLS_FEATURE_NAMES,
    UPSTREAM_PHASE_FEATURE_NAMES,
    build_default_config,
)


@pytest.mark.unit
def test_sensing_noise_upstream_phase_and_no_pressure_ablation():
    # 1) 30-dim upstream_phase_obs (20 lane + 6 base TLS + 4 upstream phase)
    tls_30 = DEFAULT_TLS_FEATURE_NAMES + UPSTREAM_PHASE_FEATURE_NAMES
    obs_30 = np.full(30, 0.4, dtype=np.float32)
    obs_30[20:24] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    obs_30[24] = 0.55
    obs_30[25] = 0.75  # pressure_norm
    obs_30[26:30] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    m30 = SensingNoiseModel(
        NoiseConfig(scale=1.0),
        lane_feature_dim=5,
        max_lanes_per_tls=4,
        tls_feature_dim=len(tls_30),
        tls_feature_names=tls_30,
        seed=11,
    )
    out_30 = m30.apply(obs_30)
    assert out_30.shape == (30,)
    # phase one-hot, green timer, and upstream phase one-hot must be untouched
    assert np.array_equal(out_30[20:25], obs_30[20:25])
    assert np.array_equal(out_30[26:30], obs_30[26:30])
    # pressure_norm at index 25 is perturbed
    assert out_30[25] != pytest.approx(obs_30[25], abs=1e-7)

    # 2) drop_pressure_feature ablation (no pressure_norm in tls_feature_names)
    tls_nop = tuple(n for n in DEFAULT_TLS_FEATURE_NAMES if n != "pressure_norm")
    obs_25 = np.full(25, 0.4, dtype=np.float32)
    obs_25[20:24] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    obs_25[24] = 0.65

    m25 = SensingNoiseModel(
        NoiseConfig(scale=1.0),
        lane_feature_dim=5,
        max_lanes_per_tls=4,
        tls_feature_dim=len(tls_nop),
        tls_feature_names=tls_nop,
        seed=11,
    )
    out_25 = m25.apply(obs_25)
    assert out_25.shape == (25,)
    assert np.array_equal(out_25[20:25], obs_25[20:25])


@pytest.mark.unit
def test_eval_noise_robustness_supports_n2_30dim_and_guards_schema(tmp_path, monkeypatch):
    import src.traffic_env.envs.multi_agent as multi_agent_mod
    import experiment.common.tripinfo as tripinfo_mod

    run_dir = (
        tmp_path
        / "models"
        / "n2_corridor_mappo_proxy_seed42"
        / "20261202_010000"
    )
    run_dir.mkdir(parents=True)
    ckpt_path = run_dir / "best_model.pt"

    tls_names = list(DEFAULT_TLS_FEATURE_NAMES + UPSTREAM_PHASE_FEATURE_NAMES)
    run_cfg = {
        "upstream_phase_obs": True,
        "env_cfg": {
            "version": "1.3.0",
            "observation": {
                "obs_mode": "proxy",
                "lane_truncated": False,
                "tls_feature_names": tls_names,
            },
        },
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_cfg), encoding="utf-8")

    actor = Actor(30, 2)
    rms = RunningMeanStd((30,))
    torch.save(
        {
            "actor_state_dict": actor.state_dict(),
            "obs_rms": rms.state_dict(),
            "env_cfg": {"version": "1.3.0"},
        },
        ckpt_path,
    )

    seen_obs_dims = []

    class _StubEnv:
        def __init__(self, *, config, gui, use_libsumo, extra_sumo_args):
            self.config = config
            self.tls_ids = list(config.tls_ids)
            seen_obs_dims.append(config.local_obs_dim)

        def reset(self, seed=None):
            return {t: np.full(30, 0.25, dtype=np.float32) for t in self.tls_ids}, {}

        def step(self, actions):
            return (
                {t: np.full(30, 0.25, dtype=np.float32) for t in self.tls_ids},
                {t: 0.0 for t in self.tls_ids},
                {t: False for t in self.tls_ids},
                {t: True for t in self.tls_ids},
                {},
            )

        def close(self):
            pass

    monkeypatch.setattr(multi_agent_mod, "MappoTrafficEnv", _StubEnv)
    monkeypatch.setattr(
        tripinfo_mod,
        "parse_tripinfo_means",
        lambda _p: {
            "mean_travel_time_s": 120.0,
            "mean_waiting_time_s": 25.0,
            "p95_waiting_time_s": 60.0,
            "n_trips": 500.0,
        },
    )

    noise_root = tmp_path / "noise_robustness"
    monkeypatch.setattr(eval_noise_robustness, "RESULTS_ROOT", noise_root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_noise_robustness.py",
            "--checkpoint",
            str(ckpt_path),
            "--network",
            "n2_corridor",
            "--seeds",
            "42",
            "--scales",
            "0.0",
            "1.0",
        ],
    )
    eval_noise_robustness.main()

    expected_dir = noise_root / "n2_corridor_mappo_proxy_seed42_20261202_010000"
    assert (expected_dir / "summary.json").is_file()
    assert (expected_dir / "sweep.csv").is_file()
    assert seen_obs_dims and all(d == 30 for d in seen_obs_dims)
    summary = json.loads((expected_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "1.3.0"
    assert summary["network"] == "n2_corridor"

    # Legacy 1.2.0 checkpoint must be refused by default
    (run_dir / "run_config.json").write_text(
        json.dumps({"env_cfg": {"version": "1.2.0", "observation": {"obs_mode": "proxy"}}}),
        encoding="utf-8",
    )
    torch.save(
        {"actor_state_dict": actor.state_dict(), "env_cfg": {"version": "1.2.0"}},
        ckpt_path,
    )
    with pytest.raises(ValueError, match=r"1\.2\.0.*1\.3\.0"):
        eval_noise_robustness.main()


@pytest.mark.unit
def test_campaign_autodiscovery_finds_revision130_without_campaign_prefix(tmp_path):
    # Non-campaign directories that must be ignored
    (tmp_path / "eval_tables").mkdir()
    (tmp_path / "noise_robustness").mkdir()
    (tmp_path / "pilot_n3_grid").mkdir()

    old_camp = tmp_path / "campaign_20260701_000000"
    old_camp.mkdir()
    (old_camp / "campaign_manifest.json").write_text(
        json.dumps({"updated_at": "2026-07-01T00:00:00", "counts": {"done": 1}, "jobs": []}),
        encoding="utf-8",
    )

    rev_camp = tmp_path / "revision130"
    rev_camp.mkdir()
    (rev_camp / "campaign_manifest.json").write_text(
        json.dumps({"updated_at": "2026-12-02T10:00:00", "counts": {"done": 2}, "jobs": []}),
        encoding="utf-8",
    )

    assert build_paper_artifacts.latest_campaign(tmp_path) == rev_camp
    assert campaign_figures.latest_campaign(tmp_path) == rev_camp
    discovered = generate_summary_stats.discover_campaign(tmp_path, None)
    assert discovered is not None
    assert discovered["dir"] == rev_camp


@pytest.mark.unit
def test_summary_discovery_beats_n3_grid_merged_and_fig_noise_separates_networks(tmp_path):
    eval_dir = tmp_path / "eval_tables"
    merged_dir = eval_dir / "n3_grid_MERGED"
    new_dir = eval_dir / "n3_grid_20261205_090000"
    n2_dir = eval_dir / "n2_corridor_20261205_090500"
    merged_dir.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    n2_dir.mkdir(parents=True)

    def _agg(travel: float) -> dict:
        return {
            "mappo": {
                "mean_travel_time_s": {"mean": travel, "std": 1.0, "ci95": 1.0, "n": 5, "values": [travel] * 5},
                "mean_waiting_time_s": {"mean": 50.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [50.0] * 5},
                "mean_time_loss_s": {"mean": 60.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [60.0] * 5},
                "p95_waiting_time_s": {"mean": 100.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [100.0] * 5},
                "n_trips": {"mean": 500.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [500.0] * 5},
            },
            "webster": {
                "mean_travel_time_s": {"mean": travel + 20.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [travel + 20.0] * 5},
                "mean_waiting_time_s": {"mean": 70.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [70.0] * 5},
                "mean_time_loss_s": {"mean": 80.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [80.0] * 5},
                "p95_waiting_time_s": {"mean": 120.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [120.0] * 5},
                "n_trips": {"mean": 480.0, "std": 1.0, "ci95": 1.0, "n": 5, "values": [480.0] * 5},
            },
        }

    (merged_dir / "summary.json").write_text(
        json.dumps({"scenario": "n3_grid", "aggregates": _agg(999.0)}),
        encoding="utf-8",
    )
    (new_dir / "summary.json").write_text(
        json.dumps({"schema_version": "1.3.0", "scenario": "n3_grid", "aggregates": _agg(250.0)}),
        encoding="utf-8",
    )
    (n2_dir / "summary.json").write_text(
        json.dumps({"schema_version": "1.3.0", "scenario": "n2_corridor", "aggregates": _agg(180.0)}),
        encoding="utf-8",
    )

    mt_paths = {p.parent.name for p in make_tables.discover_auto(eval_dir)}
    bpa_paths = {p.parent.name for p in build_paper_artifacts._discover_newest_summaries(eval_dir)}
    cf_scens = {s["scenario"]: s["aggregates"]["mappo"]["mean_travel_time_s"]["mean"] for s in campaign_figures._load_summaries(eval_dir)}
    gss = generate_summary_stats.discover_eval_tables(tmp_path)

    assert mt_paths == {"n3_grid_20261205_090000", "n2_corridor_20261205_090500"}
    assert bpa_paths == {"n3_grid_20261205_090000", "n2_corridor_20261205_090500"}
    assert cf_scens == {"n3_grid": 250.0, "n2_corridor": 180.0}
    assert gss["n3_grid"]["dir"] == new_dir

    # Per-network fig_noise separation & legacy sweep filtering
    noise_dir = tmp_path / "noise_robustness"
    for tag, net, ver, base_t in (
        ("n3_grid_legacy", "n3_grid", None, 999.0),
        ("n3_grid_130", "n3_grid", "1.3.0", 250.0),
        ("n2_corridor_130", "n2_corridor", "1.3.0", 180.0),
    ):
        d = noise_dir / tag
        d.mkdir(parents=True)
        meta = {"network": net}
        if ver is not None:
            meta["schema_version"] = ver
        (d / "summary.json").write_text(json.dumps(meta), encoding="utf-8")
        with open(d / "sweep.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "condition",
                    "mean_travel_time_s",
                    "std_travel_time_s",
                    "mean_waiting_time_s",
                    "p95_waiting_time_s",
                    "n_trips",
                    "n_seeds",
                ],
            )
            w.writeheader()
            for cond, delta in (
                ("scale_0", 0.0),
                ("scale_0.5", 3.0),
                ("scale_1", 7.0),
                ("scale_2", 14.0),
                ("delay_1step", 10.0),
                ("dropout_approach0", 18.0),
            ):
                w.writerow(
                    {
                        "condition": cond,
                        "mean_travel_time_s": base_t + delta,
                        "std_travel_time_s": 4.0,
                        "mean_waiting_time_s": 40.0,
                        "p95_waiting_time_s": 90.0,
                        "n_trips": 500,
                        "n_seeds": 5,
                    }
                )

    figs_out = tmp_path / "figs"
    campaign_figures.fig_noise(eval_dir=eval_dir, noise_dir=noise_dir, out_dir=figs_out)
    assert (figs_out / "noise_robustness.pdf").is_file()
    assert (figs_out / "noise_robustness_n3_grid.pdf").is_file()
    assert (figs_out / "noise_robustness_n2_corridor.pdf").is_file()


@pytest.mark.unit
def test_generate_ood_n4_override_and_const_pcu_moto_sweep(tmp_path, monkeypatch):
    assert generate_ood_scenarios._resolve_scale("n2_corridor", 12, "auto") == pytest.approx(0.5)
    assert generate_ood_scenarios._resolve_scale("n3_grid", 24, "auto") == pytest.approx(4.0)
    assert generate_ood_scenarios._resolve_scale("n4_irregular", 18, "auto") == pytest.approx(3.0)

    net_dir = tmp_path / "n3_grid"
    net_dir.mkdir(parents=True)
    # Minimal fringe net: 2 fringe nodes (F0, F1) connected via internal J0
    (net_dir / "intersections.net.xml").write_text(
        "<net>\n"
        '  <edge id="in0" from="F0" to="J0"/>\n'
        '  <edge id="out0" from="J0" to="F0"/>\n'
        '  <edge id="in1" from="F1" to="J0"/>\n'
        '  <edge id="out1" from="J0" to="F1"/>\n'
        '  <edge id="c0" from="J0" to="J1"/>\n'
        '  <edge id="c1" from="J1" to="J0"/>\n'
        '  <edge id="in2" from="F2" to="J1"/>\n'
        '  <edge id="out2" from="J1" to="F2"/>\n'
        "</net>\n",
        encoding="utf-8",
    )
    (net_dir / "vtypes.add.xml").write_text(
        "<additional>\n"
        '  <vTypeDistribution id="mixed_traffic">\n'
        '    <vType id="moto" probability="0.73"/>\n'
        '    <vType id="car" probability="0.17"/>\n'
        '    <vType id="truck" probability="0.07"/>\n'
        '    <vType id="bus" probability="0.03"/>\n'
        "  </vTypeDistribution>\n"
        "</additional>\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(generate_ood_scenarios, "NETWORKS_DIR", tmp_path)
    monkeypatch.setattr(generate_ood_scenarios, "route_with_duarouter", lambda *a, **kw: False)

    generate_ood_scenarios.gen_moto_pcu_sweep("n3_grid", seed=42, scale_arg="auto")

    counts = {}
    pcu_loads = {}
    for pct in (50, 73, 90):
        cfg_file = net_dir / f"sumo_config_moto{pct}_constpcu.sumocfg"
        trips_file = net_dir / f"demand_moto{pct}_constpcu.trips.xml"
        assert cfg_file.is_file()
        assert trips_file.is_file()
        n_trips = len(list(ET.parse(trips_file).getroot().iter("trip")))
        counts[pct] = n_trips
        mix_pcu = generate_ood_scenarios.mean_pcu_per_vehicle(
            generate_ood_scenarios.compute_moto_probs(pct)
        )
        pcu_loads[pct] = n_trips * mix_pcu

    assert counts[50] < counts[73] < counts[90]
    assert pcu_loads[50] == pytest.approx(pcu_loads[73], rel=0.10)
    assert pcu_loads[90] == pytest.approx(pcu_loads[73], rel=0.10)


@pytest.mark.unit
def test_paired_hierarchical_bootstrap_cancels_route_variance():
    # Large route-to-route shift (200..440s) would mask a 15s gain under unpaired tests,
    # while paired hierarchical bootstrap isolates the consistent per-route gain.
    route_baselines = {42: 200.0, 123: 260.0, 456: 320.0, 789: 380.0, 1337: 440.0}
    raw_rows = []
    for rs, base in route_baselines.items():
        raw_rows.append(
            {
                "method": "actuated",
                "ckpt_idx": -1,
                "train_seed": "",
                "route_seed": rs,
                "mean_travel_time_s": base,
                "mean_waiting_time_s": base * 0.4,
                "mean_time_loss_s": base * 0.6,
                "p95_waiting_time_s": base * 0.9,
                "n_trips": 1000.0,
            }
        )
        for ci, ts in enumerate((42, 123, 456, 789, 1337)):
            raw_rows.append(
                {
                    "method": "mappo",
                    "ckpt_idx": ci,
                    "train_seed": ts,
                    "route_seed": rs,
                    "mean_travel_time_s": base - 15.0 + (ci - 2) * 0.5,
                    "mean_waiting_time_s": base * 0.4 - 6.0,
                    "mean_time_loss_s": base * 0.6 - 10.0,
                    "p95_waiting_time_s": base * 0.9 - 12.0,
                    "n_trips": 1000.0,
                }
            )

    boot = eval_compare.paired_hierarchical_bootstrap(raw_rows, reference="mappo", n_boot=2000, seed=42)
    res = boot["mean_travel_time_s"]["actuated"]
    assert res["n_routes"] == 5
    assert res["n_ckpts_ref"] == 5
    assert res["n_ckpts_method"] == 1
    assert res["diff_ref_minus_method"] == pytest.approx(-15.0, abs=0.2)
    assert res["ci95_high"] < 0.0
    assert res["p_boot"] < 0.01
    assert res["p_boot_holm"] < 0.01
