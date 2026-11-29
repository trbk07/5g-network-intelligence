"""Allowlisted cloud transport and readable review/worker notebooks; no fitting."""

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from src.data.io import sha256 as file_sha256
from src.data.panel import load_panel, save_panel, Panel

NOTEBOOK = "47_causal_network_features_and_alert_policy.ipynb"
SLUG = "5g-ni-causal-network-features-and-alert-policy"


def sha256(path):
    return file_sha256(Path(path))


def notebook(commit, bundle_hash, training=False, manifest_hash=None):
    cells = []

    def add(kind, source):
        cell = {"cell_type": kind, "metadata": {}, "id": f"core-quality-{len(cells):02d}",
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", "# 5G Network Intelligence — Causal Network Features and Alert Policy\n\n"
        "## Questions and hypotheses\n\n"
        "Can observed cell/BS context or recent beam activity improve causal40 LightGBM? "
        "Can saved direct-risk scores improve recall under the same 5% FPR policy budget? "
        "Existing diagnostics show zero/active trade-offs and weak fixed-0.5 risk recall. "
        "No model gain, calibrated probability or congestion detection is assumed.\n\n"
        "## Frozen temporal protocol\n\n"
        "Development folds: fit/stop/score = 335/383/443 and 395/443/503. "
        "All hours >=504 are absent from this transport. Three arms C0/H/A, "
        "three horizons +1/+6/+24h, seed17, stride2, at most 18 fits; no combined arm. "
        "C0 uses unchanged C1 parameters. Compare matched hurdle and fixed 80/20 "
        "hurdle/MLP-B scores as well as three naive baselines.\n\n"
        "Risk reuses unchanged inner2 classifiers (fit<=395, stopping<=443). "
        "Policy targets end at 473; later targets through503 form a separate assessment. "
        "At +24h, the original scoring contract leaves only seven policy origins; report this limitation. "
        "Select thresholds and strongest point control only on policy labels; report actual "
        "assessment FPR without readjustment. These are reused development windows, never a fresh test.\n")
    add("code", f"RUN_TRAINING = {training!r}\nSOURCE_COMMIT = {commit!r}\nBUNDLE_SHA256 = {bundle_hash!r}\nINPUT_MANIFEST_SHA256 = {manifest_hash!r}\n")
    add("markdown", "## Configuration and reproducible source\n\n"
        "The private source dataset contains named Python modules, this protocol, a "
        "504-hour prefix and previously verified comparator scores. A manifest pins "
        "each file. Checkpoints are retained only in Kaggle Output. "
        "Review Run All does not fit or select policy thresholds.\n")
    add("code", "from pathlib import Path\nimport hashlib, json, os, shutil, subprocess, sys, tarfile, zipfile\n"
        "if RUN_TRAINING:\n"
        "    if os.name == 'nt' or not Path('/kaggle/working').is_dir():\n"
        "        raise RuntimeError('Hosted Kaggle execution is required')\n"
        "    bundles = list(Path('/kaggle/input').rglob('core_quality_source.zip'))\n"
        "    PROJECT = Path('/kaggle/working/core_quality')\n"
        "    PROJECT.mkdir(exist_ok=False)\n"
        "    if len(bundles) == 1:\n"
        "        if hashlib.sha256(bundles[0].read_bytes()).hexdigest() != BUNDLE_SHA256:\n"
        "            raise RuntimeError('Source transport checksum mismatch')\n"
        "        with zipfile.ZipFile(bundles[0]) as archive:\n"
        "            for name in archive.namelist():\n"
        "                if not (PROJECT / name).resolve().is_relative_to(PROJECT.resolve()):\n"
        "                    raise RuntimeError('Unsafe archive member')\n"
        "            archive.extractall(PROJECT)\n"
        "    elif not bundles:\n"
        "        # Kaggle automatically extracts uploaded ZIP datasets. Preserve\n"
        "        # the same source identity by checking the pinned member manifest.\n"
        "        manifests = [p for p in Path('/kaggle/input').rglob('input_manifest.json')\n"
        "            if hashlib.sha256(p.read_bytes()).hexdigest() == INPUT_MANIFEST_SHA256]\n"
        "        if len(manifests) != 1:\n"
        "            raise RuntimeError('Attach exactly one source with the pinned manifest')\n"
        "        manifest_path = manifests[0]\n"
        "        pinned = json.loads(manifest_path.read_text())\n"
        "        for name, digest in pinned['files'].items():\n"
        "            source = (manifest_path.parent / name).resolve()\n"
        "            if not source.is_relative_to(manifest_path.parent.resolve()):\n"
        "                raise RuntimeError('Unsafe source member')\n"
        "            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:\n"
        "                raise RuntimeError(f'Source member checksum mismatch: {name}')\n"
        "            destination = PROJECT / name\n"
        "            destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "            shutil.copyfile(source, destination)\n"
        "        shutil.copyfile(manifest_path, PROJECT / 'input_manifest.json')\n"
        "    else:\n        raise RuntimeError('Ambiguous source attachments')\n"
        "    os.chdir(PROJECT)\n    sys.path.insert(0, str(PROJECT))\n"
        "    os.environ['SOURCE_GIT_COMMIT'] = SOURCE_COMMIT\n"
        "    import yaml\n    print(yaml.safe_load(Path('configs/core_quality.yaml').read_text()))\n"
        "else:\n    print('Review only: no fitting, calibration or threshold selection.')\n")
    add("markdown", "## Preprocessing and feature contract\n\n"
        "Zero is observed; NaN is missing. No fitted beam summaries enter inputs. "
        "H adds cell/BS current and trailing means, observed active fractions and "
        "beam share with complete-group denominator guards. A adds observed activity, "
        "missing fractions, transitions, censored time-since-positive and trailing quantiles. "
        "Group means describe usage, not physical capacity. See "
        "`src/features/network_context.py` for the shared training/history-only inference builder.\n")
    add("markdown", "## Model, training and debugging controls\n\n"
        "LightGBM L1,31 leaves,lr=.05,500-round cap,patience50,deterministic CPU. "
        "Risk has no new fit and no calibrator. Synthetic feature/causality tests "
        "and even synthetic policy selection run on the hosted worker before fitting. "
        "A nonzero exit preserves logs and partial outputs; never silently rerun.\n")
    add("code", "if RUN_TRAINING:\n"
        "    subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',\n"
        "                    'tests/unit/test_network_context.py'], check=True)\n"
        "    Path('reports').mkdir(exist_ok=True)\n"
        "    with Path('reports/core_quality_worker.log').open('w') as log:\n"
        "        process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.run_core_quality'],\n"
        "            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "        for line in process.stdout:\n"
        "            print(line, end='', flush=True)\n            log.write(line)\n            log.flush()\n"
        "        status = process.wait()\n"
        "    with tarfile.open('/kaggle/working/core_quality_results.tar.gz', 'w:gz') as archive:\n"
        "        for folder in ('reports', 'artifacts/core_quality'):\n"
        "            if Path(folder).exists():\n                archive.add(folder, arcname=folder)\n"
        "    if status:\n        raise RuntimeError(f'Worker failed ({status}); inspect retained evidence')\n")
    add("markdown", "## Evaluation, diagnostics and uncertainty\n\n"
        "MAE/RMSE use original DLPRB usage units; WAPE is an error/actual ratio. "
        "Every model shares horizon/origin/beam axes and the same finite target mask. "
        "Report active MAE, strict zero FP, transitions, fit-load tiers and fit-P90 peaks. "
        "Risk reports AP,Brier for raw direct scores,counts,precision/recall/F1/FPR, "
        "ranking Recall@5%FPR and frozen-threshold performance separately. "
        "Ranking thresholds computed on assessment are descriptive only and never saved as policies. "
        "Paired BS-cluster intervals use500 draws,seed17; they do not establish new-network generalization.\n")
    add("code", "import pandas as pd\nfrom IPython.display import display\n"
        "for name in ('forecast_ablation.csv', 'risk_comparison.csv'):\n"
        "    candidates = [Path('reports/core_quality') / name, Path('../reports/core_quality') / name]\n"
        "    if Path('/kaggle/input').is_dir():\n"
        "        candidates += list(Path('/kaggle/input').rglob(name))\n"
        "    path = next((p for p in candidates if p.is_file()), None)\n"
        "    if path:\n        print(name)\n        display(pd.read_csv(path))\n"
        "    else:\n        print(f'{name}: no completed evidence attached')\n")
    add("markdown", "## Conclusions and limits\n\n"
        "Use the saved evidence and `reports/core_quality/final_report.md`; do not "
        "assume a win from a successful execution. Point improvement needs >=3% mean "
        "relative gain against matched C0, no horizon worse by>2%, and support versus "
        "strong research controls. Risk needs >=10pp mean recall gain at the declared "
        "budget with no horizon down>5pp, plus AP/coverage checks. The assessment FPR "
        "can exceed the policy budget under drift; report failure honestly. "
        "A fresh compatible test and uncertainty support are necessary before promotion. "
        "The frozen v1.0.0 champion remains deployed. Historical P90/P95 events "
        "are not verified congestion. One seed and repeated development limit all claims.\n")
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main(refresh=False):
    if refresh:
        info = json.loads(Path("reports/core_quality/package.json").read_text())
        for training, path in ((False, Path("notebooks") / NOTEBOOK),
                               (True, Path(info["stage"]) / "worker" / NOTEBOOK)):
            path.write_text(json.dumps(notebook(info["source_commit"], info["bundle_sha256"],
                training=training, manifest_hash=info["input_manifest_sha256"]), indent=2,
                ensure_ascii=False), encoding="utf-8")
        print("Refreshed launcher/review only; original source bundle unchanged.")
        return
    commit = subprocess.check_output(["git", "-c", "safe.directory=D:/5G", "rev-parse", "HEAD"], text=True).strip()
    stage = Path(f".cache/core-quality-{commit[:8]}")
    stage.mkdir(parents=True, exist_ok=False)
    source = stage / "source"
    source.mkdir()
    paths = list(Path("src").rglob("*.py")) + [Path(p) for p in (
        "scripts/__init__.py", "scripts/run_core_quality.py", "configs/core_quality.yaml",
        "tests/__init__.py", "tests/conftest.py", "tests/unit/test_network_context.py", "LICENSE")]
    for path in paths:
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    # Prefix extraction is permitted preprocessing, not local EDA/model evaluation.
    canonical = load_panel("data/processed/panel.npz")
    prefix = Panel(canonical.values[:504], canonical.time[:504], canonical.beam_ids,
                   {**canonical.metadata, "canonical_panel_sha256": sha256("data/processed/panel.npz"),
                    "prefix_only": [0, 503], "original_values_504_onward_present": False})
    save_panel(prefix, source / "inputs/development_panel.npz")
    with np.load(source / "inputs/development_panel.npz", allow_pickle=False) as check:
        assert check["values"].shape == (504, 2880, 4)
    for folder in ("hurdle_research", "risk_probability", "mlp_blend", "temporal_mlp"):
        origin = Path("artifacts") / folder
        if folder == "hurdle_research":
            selected = list(origin.glob("inner*/h*/score.npz"))
        elif folder == "risk_probability":
            selected = list((origin / "inner2").rglob("*_score.npz")) + [origin / "inner2/thresholds.npz"]
        elif folder == "mlp_blend":
            selected = list(origin.glob("confirmation_h*.npz")) + [origin / "selection.json"]
        else:
            selected = list((origin / "inner1/B").glob("score_h*.npz"))
        for path in selected:
            target = source / "inputs" / path.relative_to("artifacts")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    manifest = {"source_commit": commit, "files": {
        p.relative_to(source).as_posix(): sha256(p) for p in sorted(source.rglob("*")) if p.is_file()},
        "checkpoints_in_transport": False, "data_indices": [0, 503],
        "comparator_manifests": {name: sha256(Path("artifacts") / name / "manifest.json")
                                 for name in ("hurdle_research", "risk_probability", "mlp_blend", "temporal_mlp")}}
    (source / "input_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dataset = stage / "dataset"
    dataset.mkdir()
    bundle = dataset / "core_quality_source.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(source.rglob("*")):
            if p.is_file():
                archive.write(p, p.relative_to(source).as_posix())
    digest = sha256(bundle)
    (dataset / "dataset-metadata.json").write_text(json.dumps({
        "id": "truongbaokien/5g-ni-core-quality-v8-source",
        "title": "5G NI Core Quality V8 Source", "licenses": [{"name": "MIT"}]}))
    manifest_digest = sha256(source / "input_manifest.json")
    review = notebook(commit, digest, manifest_hash=manifest_digest)
    Path("notebooks", NOTEBOOK).write_text(json.dumps(review, indent=2, ensure_ascii=False), encoding="utf-8")
    worker = stage / "worker"
    worker.mkdir()
    (worker / NOTEBOOK).write_text(json.dumps(notebook(commit, digest, training=True, manifest_hash=manifest_digest), indent=2,
                                             ensure_ascii=False), encoding="utf-8")
    (worker / "kernel-metadata.json").write_text(json.dumps({
        "id": f"truongbaokien/{SLUG}", "title": "5G NI Causal Network Features and Alert Policy",
        "code_file": NOTEBOOK, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": ["truongbaokien/5g-ni-core-quality-v8-source"],
        "kernel_sources": [], "competition_sources": []}, indent=2))
    evidence = {"source_commit": commit, "bundle_sha256": digest, "bytes": bundle.stat().st_size,
        "input_manifest_sha256": sha256(source / "input_manifest.json"),
        "source_files": len(manifest["files"]), "training_performed": False,
        "checkpoints_in_transport": False, "original_values_504_onward_present": False,
        "stage": stage.as_posix()}
    Path("reports/core_quality/package.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-notebooks", action="store_true")
    main(refresh=parser.parse_args().refresh_notebooks)
