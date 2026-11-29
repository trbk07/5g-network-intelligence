"""Bounded hosted-only GBDT ablation and saved-score risk policy assessment."""

import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.io import sha256 as file_sha256
from src.data.panel import load_panel
from src.data.schema import parse_beam_id
from src.evaluation.bootstrap import paired_cluster_ci
from src.evaluation.metrics import assign_load_tiers
from src.evaluation.origins import evaluation_origins, train_origins
from src.features.network_context import build_network_features, feature_names
from src.risk.alert_policy import decision_metrics, select_threshold
from src.risk.temporal_policy import validate_policy_assessment_chronology
from src.risk.thresholds import Thresholds
from src.utils.config import load_config
from src.utils.runtime import require_cloud_training


def sha256(path):
    return file_sha256(Path(path))


def write_json(path, value):
    """Strict JSON: undefined metrics become null, never nonstandard NaN."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        return x
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")


def load_score(path, actual, origins, beams, column="predicted"):
    """Reject silent reordering, missing cases or unmatched target populations."""
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["origins"], origins)
        np.testing.assert_array_equal(data["beam_ids"], beams)
        np.testing.assert_array_equal(data["actual"].reshape(actual.shape), actual)
        result = data[column].reshape(actual.shape)
    if not np.isfinite(result[np.isfinite(actual)]).all():
        raise ValueError(f"Coverage loss in saved comparator {path}")
    return result


def metrics(actual, predicted, mask):
    """Pooled original-unit metrics and coverage on one shared comparison mask."""
    y, p = actual[mask], predicted[mask]
    error = np.abs(y - p)
    zero, positive = y == 0, y > 0
    return {"n_valid": len(y), "n_total": actual.size,
            "coverage": float(mask.mean()), "mae": float(error.mean()),
            "rmse": float(np.sqrt(np.mean((y - p)**2))),
            "wape": float(error.sum() / np.abs(y).sum()) if np.abs(y).sum() else None,
            "active_mae": float(error[positive].mean()) if positive.any() else None,
            "zero_fp": float((p[zero] > 0).mean()) if zero.any() else None}


def risk_ci(labels, candidate, control, mask, clusters, repetitions, seed):
    """Paired recall/precision differences with the same BS draws across policies."""
    labels, candidate, control = labels.reshape(mask.shape), candidate.reshape(mask.shape), control.reshape(mask.shape)
    totals = []
    for cluster in np.unique(clusters):
        selected = mask & (clusters == cluster)[None, :]
        positive = labels == 1
        totals.append([int((selected & positive & candidate).sum()),
                       int((selected & positive & control).sum()),
                       int((selected & positive).sum()),
                       int((selected & candidate).sum()), int((selected & control).sum())])
    totals = np.asarray(totals, dtype=float)
    draws = np.random.default_rng(seed).multinomial(
        len(totals), np.full(len(totals), 1 / len(totals)), repetitions)
    boot = draws @ totals
    result = {}
    for name, left, right in (("recall", 2, 2), ("precision", 3, 4)):
        valid = (boot[:, left] > 0) & (boot[:, right] > 0)
        differences = boot[valid, 0] / boot[valid, left] - boot[valid, 1] / boot[valid, right]
        result[name] = {"lower": float(np.quantile(differences, 0.025)) if len(differences) else None,
                        "upper": float(np.quantile(differences, 0.975)) if len(differences) else None,
                        "valid_resamples": int(valid.sum())}
    return result


def run_risk(panel, cfg, out, clusters):
    """Reuse frozen inner2 models' saved scores; no model refit or calibration."""
    # Validate every horizon before loading scores or fitting any policy. The
    # historical target-only split fails this guard at +6h/+24h; it must not be
    # rerun or silently repaired under the same protocol/evidence namespace.
    partitions = {}
    for h in cfg["horizons"]:
        origins = evaluation_origins(443, 503, h)
        policy_time = origins + h <= cfg["risk"]["policy_target_end"]
        assessment_time = ~policy_time
        validate_policy_assessment_chronology(origins, h, policy_time, assessment_time)
        partitions[h] = (origins, policy_time, assessment_time)
    root = Path("inputs")
    thresholds = Thresholds.load(root / "risk_probability/inner2/thresholds.npz")
    if thresholds.fit_end != 395 or thresholds.beam_ids != panel.beam_ids:
        raise ValueError("Risk threshold fit scope or beam axis mismatch")
    budget = cfg["risk"]["fpr_budget"]
    rows, ci_rows, policies, records = [], [], {}, []
    for h in cfg["horizons"]:
        origins, policy_time, assessment_time = partitions[h]
        actual = panel.values[origins + h, :, 0]
        controls = {
            "persistence": panel.values[origins, :, 0],
            "seasonal24": panel.values[origins + h - 24, :, 0],
            "seasonal168": panel.values[origins + h - 168, :, 0],
            "hurdle": load_score(root / f"hurdle_research/inner2/h{h}/score.npz",
                                 actual, origins, panel.beam_ids, "hurdle_median"),
            "fixed_mlp_blend": load_score(root / f"mlp_blend/confirmation_h{h}.npz",
                                          actual, origins, panel.beam_ids),
        }
        for level in ("warning", "critical"):
            cutoffs = getattr(thresholds, level)
            labels = np.where(np.isfinite(actual) & thresholds.valid[None, :],
                              actual >= cutoffs[None, :], np.nan)
            probability = load_score(root / f"risk_probability/inner2/h{h}/{level}_score.npz",
                                     actual, origins, panel.beam_ids)
            # Compare continuous point margins under exactly the same budget;
            # deterministic point>=historical cutoff is retained as a separate row.
            scores = {name: prediction - cutoffs for name, prediction in controls.items()}
            scores["direct_risk"] = probability
            common = np.isfinite(labels)
            for score in scores.values():
                common &= np.isfinite(score)
            if common.sum() != np.isfinite(labels).sum():
                raise ValueError("Risk comparison cannot shrink the eligible population")
            labels = np.where(common, labels, np.nan)
            selected, fitted = {}, {}
            for name, score in scores.items():
                threshold, fitted[name] = select_threshold(labels[policy_time], score[policy_time], budget)
                selected[name] = threshold
                policies[f"h{h}_{level}_{name}"] = {"threshold": threshold,
                    "policy_metrics": fitted[name], "score_kind": "raw_ranking_score",
                    "model_refit": False, "policy_target_indices":
                        [int((origins[policy_time]+h).min()), int((origins[policy_time]+h).max())]}
            # Strongest control is selected only from policy labels. It cannot
            # switch to whichever comparator happens to look strongest on assessment.
            strongest = sorted(controls, key=lambda name: (
                -fitted[name]["recall"], fitted[name]["fpr"], name))[0]
            for name, score in scores.items():
                for partition, time_mask in (("policy", policy_time), ("assessment", assessment_time)):
                    y, s = labels[time_mask], score[time_mask]
                    valid = np.isfinite(y)
                    result = decision_metrics(y, s, selected[name])
                    diagnostic_threshold, ranking = select_threshold(y, s, budget)
                    del diagnostic_threshold  # Oracle curve diagnostic, never a deployed cutoff.
                    result.update(average_precision=float(average_precision_score(y[valid], s[valid])),
                        recall_at_fixed_fpr=ranking["recall"],
                        brier=float(np.mean((y[valid]-s[valid])**2)) if name == "direct_risk" else None)
                    rows.append({"horizon": h, "level": level, "model": name,
                        "partition": partition, "threshold": selected[name],
                        "strongest_policy_control": strongest, "fpr_budget": budget,
                        "budget_met": result["fpr"] <= budget,
                        "n_origins": int(time_mask.sum()), "n_eligible_beams": int(thresholds.valid.sum()),
                        "coverage": float(valid.sum() / (time_mask.sum() * thresholds.valid.sum())),
                        **result})
                if name in controls:
                    rows.append({"horizon": h, "level": level, "model": name,
                        "partition": "assessment_deterministic", "threshold": 0,
                        **decision_metrics(labels[assessment_time], score[assessment_time], 0)})
            s = assessment_time
            ci = risk_ci(labels[s], scores["direct_risk"][s] >= selected["direct_risk"],
                         scores[strongest][s] >= selected[strongest], common[s], clusters,
                         cfg["bootstrap_repetitions"], cfg["seed"])
            ci_rows.append({"horizon": h, "level": level, "comparator": strongest, **ci})
            record = out / f"risk_h{h}_{level}.npz"
            np.savez_compressed(record, labels=labels, origins=origins,
                beam_ids=np.asarray(panel.beam_ids), policy_time=policy_time,
                **scores)
            records.append(record.name)
    pd.DataFrame(rows).to_csv(out / "risk_comparison.csv", index=False)
    write_json(out / "risk_policies.json", {"protocol": cfg["risk"], "policies": policies,
        "warning": "Reused development. Scores are not calibrated deployment probabilities."})
    write_json(out / "risk_intervals.json", ci_rows)
    return records


def main():
    require_cloud_training()
    cfg = load_config("configs/core_quality.yaml")
    started = time.monotonic()
    out = Path("reports/core_quality")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run_metadata.json").exists():
        raise ValueError("Refusing duplicate execution in the same namespace")
    panel = load_panel("inputs/development_panel.npz")
    if len(panel.time) != 504 or not np.array_equal(panel.time, np.arange(504)):
        raise ValueError("Only the frozen 0..503 development prefix is allowed")
    manifest = json.loads(Path("input_manifest.json").read_text())
    for path, digest in manifest["files"].items():
        if sha256(path) != digest:
            raise ValueError(f"Transport/source hash mismatch: {path}")
    metadata = {"protocol": cfg, "source_commit": os.environ.get("SOURCE_GIT_COMMIT"),
        "input_manifest_sha256": sha256("input_manifest.json"),
        "config_sha256": sha256("configs/core_quality.yaml"),
        "dataset_provenance": panel.metadata, "seed": cfg["seed"],
        "python": platform.python_version(), "lightgbm": lgb.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "device": "hosted_kaggle_cpu",
        "platform": platform.platform(), "holdout_used": False,
        "validation_504_671_used": False, "production_promoted": False,
        "model_fits": 0, "status": "RUNNING"}
    write_json(out / "run_metadata.json", metadata)
    clusters = np.array([parse_beam_id(b)[0] for b in panel.beam_ids])
    # Risk first: the plan prioritizes policy over additional point polishing.
    run_risk(panel, cfg, out, clusters)
    rows, intervals, diagnostics = [], [], []
    model_root = Path("artifacts/core_quality")
    for fold in cfg["folds"]:
        tiers = assign_load_tiers(panel.values[:fold["fit_end"]+1, :, 0])
        for h in cfg["horizons"]:
            if time.monotonic() - started >= cfg["max_hosted_seconds"]:
                raise RuntimeError("Hosted runtime budget exhausted; do not expand the search")
            fit_o = train_origins(fold["fit_end"], h, stride=cfg["training_stride"])
            stop_o = evaluation_origins(fold["fit_end"], fold["stop_end"], h)
            score_o = evaluation_origins(fold["stop_end"], fold["score_end"], h)
            y = panel.values[fit_o+h, :, 0].reshape(-1)
            sy = panel.values[stop_o+h, :, 0].reshape(-1)
            actual = panel.values[score_o+h, :, 0]
            forecasts = {"persistence": panel.values[score_o, :, 0],
                "seasonal24": panel.values[score_o+h-24, :, 0],
                "seasonal168": panel.values[score_o+h-168, :, 0]}
            source = Path("inputs/hurdle_research") / fold["name"] / f"h{h}/score.npz"
            forecasts["hurdle"] = load_score(source, actual, score_o, panel.beam_ids, "hurdle_median")
            if fold["name"] == "inner2":
                forecasts["fixed_mlp_blend"] = load_score(
                    f"inputs/mlp_blend/confirmation_h{h}.npz", actual, score_o, panel.beam_ids)
            else:
                mlp = load_score(f"inputs/temporal_mlp/inner1/B/score_h{h}.npz",
                                 actual, score_o, panel.beam_ids)
                forecasts["fixed_mlp_blend"] = 0.8 * forecasts["hurdle"] + 0.2 * mlp
            for arm in cfg["arms"]:
                if metadata["model_fits"] >= cfg["max_fits"]:
                    raise RuntimeError("Predeclared fit budget exhausted")
                clock = time.monotonic()
                x, sx, qx = [build_network_features(panel.values, o, h, panel.beam_ids, arm)
                             for o in (fit_o, stop_o, score_o)]
                names = feature_names(arm)
                valid, stop_valid = np.isfinite(y), np.isfinite(sy)
                train = lgb.Dataset(x[valid], label=y[valid], feature_name=names)
                stop = lgb.Dataset(sx[stop_valid], label=sy[stop_valid], reference=train, feature_name=names)
                params = {**cfg["params"], "metric": "mae", "seed": cfg["seed"],
                          "num_threads": cfg["threads"], "deterministic": True,
                          "force_col_wise": True, "verbosity": -1}
                history = {}
                booster = lgb.train(params, train, num_boost_round=cfg["max_rounds"],
                    valid_sets=[stop], callbacks=[lgb.early_stopping(cfg["patience"], verbose=False),
                                                  lgb.record_evaluation(history)])
                folder = model_root / fold["name"] / arm / f"h{h}"
                folder.mkdir(parents=True, exist_ok=False)
                booster.save_model(str(folder / "model.txt"))
                loaded = lgb.Booster(model_file=str(folder / "model.txt"))
                prediction = loaded.predict(qx, num_threads=cfg["threads"])
                np.testing.assert_allclose(prediction[:64], booster.predict(qx[:64]), atol=1e-12, rtol=0)
                forecasts[arm] = prediction.reshape(actual.shape)
                # Explicit history-window prediction parity, including cell/BS context.
                origin = int(score_o[0])
                single = build_network_features(panel.values[origin-167:origin+1],
                    np.array([167]), h, panel.beam_ids, arm, phase_origins=np.array([origin]))
                np.testing.assert_allclose(loaded.predict(single, num_threads=cfg["threads"]),
                    forecasts[arm][0], atol=1e-12, rtol=0)
                write_json(folder / "meta.json", {"fold": fold, "horizon": h, "arm": arm,
                    "feature_names": names, "schema_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
                    "best_iteration": booster.best_iteration, "history": history,
                    "seconds": time.monotonic()-clock, "source_commit": metadata["source_commit"],
                    "params": params, "training_stride": cfg["training_stride"],
                    "n_fit_targets": int(valid.sum()), "n_missing_fit_targets": int((~valid).sum()),
                    "n_stop_targets": int(stop_valid.sum()), "n_missing_stop_targets": int((~stop_valid).sum()),
                    "model_sha256": sha256(folder / "model.txt")})
                metadata["model_fits"] += 1
                metadata["elapsed_seconds"] = time.monotonic()-started
                write_json(out / "run_metadata.json", metadata)
                print(f"COMPLETED {fold['name']} h{h} {arm}: rounds={booster.best_iteration}, "
                      f"seconds={time.monotonic()-clock:.1f}", flush=True)
                del x, sx, qx, train, stop, booster, loaded
                gc.collect()
            common = np.isfinite(actual)
            for prediction in forecasts.values():
                if not np.isfinite(prediction[common]).all():
                    raise ValueError("Coverage loss: cannot reduce mask to improve metrics")
            for name, prediction in forecasts.items():
                rows.append({"fold": fold["name"], "horizon": h, "model": name,
                             "n_origins": len(score_o), **metrics(actual, prediction, common)})
                subsets = {"zero": actual == 0, "positive": actual > 0,
                    "zero_to_active": (panel.values[score_o, :, 0] == 0) & (actual > 0)}
                cutoff = np.nanquantile(panel.values[:fold["fit_end"]+1, :, 0], 0.9, axis=0)
                subsets["fit_p90_exceedance"] = actual >= cutoff
                for tier in ("Low", "Mid", "High"):
                    subsets[f"load_{tier}"] = np.broadcast_to(tiers == tier, actual.shape)
                for segment, selected in subsets.items():
                    if (common & selected).any():
                        diagnostics.append({"fold": fold["name"], "horizon": h, "model": name,
                            "segment": segment, **metrics(actual, prediction, common & selected)})
            for arm in ("hier_h", "hier_a"):
                for control in ("hier_c0", "hurdle", "fixed_mlp_blend"):
                    intervals.append({"fold": fold["name"], "horizon": h, "model": arm,
                        "control": control, **paired_cluster_ci(actual, forecasts[arm], forecasts[control],
                            clusters, common, repetitions=cfg["bootstrap_repetitions"], seed=cfg["seed"])})
            np.savez_compressed(out / f"point_{fold['name']}_h{h}.npz", actual=actual,
                origins=score_o, beam_ids=np.asarray(panel.beam_ids), common_mask=common, **forecasts)
            pd.DataFrame(rows).to_csv(out / "forecast_ablation.csv", index=False)
            pd.DataFrame(intervals).to_csv(out / "forecast_intervals.csv", index=False)
            pd.DataFrame(diagnostics).to_csv(out / "forecast_diagnostics.csv", index=False)
    metadata.update(status="COMPLETE", elapsed_seconds=time.monotonic()-started)
    write_json(out / "run_metadata.json", metadata)
    write_json(out / "output_manifest.json", {"files": {
        p.as_posix(): sha256(p) for root in (out, model_root) for p in root.rglob("*")
        if p.is_file() and p.name != "output_manifest.json"}})
    print("CORE_QUALITY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
