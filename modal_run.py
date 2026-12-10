"""Modal GPU orchestrator for Soft-MTP vs Dynamic Byte-Chunking experiments.

Runs:
  - Main benchmark: 4 objectives (ntp, hard_mtp, soft_mtp, hnet_soft_mtp) x 3 seeds (42, 137, 2025)
  - Ablation suite:
      * hnet_ntp (H-Net without Soft-MTP, 3 seeds)
      * soft_mtp with horizon k=2 and k=6 (seed 42)
      * hnet_soft_mtp with target compression N=2 and N=6 (seed 42)

Saves all raw JSON, summary CSV, statistical tests, and 3D visualization trajectories to `results/`.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import modal
import numpy as np
from scipy import stats

app = modal.App("soft-mtp-concept-boundaries")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.1",
        "numpy==1.26.4",
        "scipy==1.13.1",
        "scikit-learn==1.5.1",
    )
    .add_local_dir("src", remote_path="/root/src")
)


@app.function(image=image, gpu="A10G", timeout=1800)
def run_job(job: Dict) -> Dict:
    import sys
    sys.path.insert(0, "/root")
    from src.experiment import run_single_experiment

    return run_single_experiment(**job)


def _mean_std_ci(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": ci95, "values": [float(v) for v in vals]}


def _paired_ttest(a: List[float], b: List[float]) -> Dict[str, float]:
    t_stat, p_val = stats.ttest_rel(a, b)
    diff = float(np.mean(a) - np.mean(b))
    return {"diff": diff, "t_stat": float(t_stat), "p_value": float(p_val)}


def _compute_cross_model_alignment(runs_seed42: Dict[str, Dict]) -> Dict:
    """Measure alignment between each model's latent gradient jump and H-Net's learned router_p."""
    from sklearn.metrics import normalized_mutual_info_score

    hnet_sig = runs_seed42["hnet_soft_mtp"]["alignment_signals"]
    router_p = np.array(hnet_sig["router_p"], dtype=np.float32)[:, 1:].reshape(-1)
    router_bin = (router_p >= 0.5).astype(np.uint8)

    alignment = {}
    for obj_name, run in runs_seed42.items():
        sig = run["alignment_signals"]
        gj = np.array(sig["grad_jump"], dtype=np.float32)[:, 1:].reshape(-1)
        cj = np.array(sig["cosine_jump"], dtype=np.float32)[:, 1:].reshape(-1)

        r_grad, p_grad = stats.pearsonr(gj, router_p)
        rho_grad, _ = stats.spearmanr(gj, router_p)
        r_cos, _ = stats.pearsonr(cj, router_p)

        # Match boundary density of router_bin for fair binary NMI & F1 comparison
        q_th = np.quantile(gj, 1.0 - float(router_bin.mean()))
        gj_bin = (gj >= q_th).astype(np.uint8)
        nmi_vs_router = float(normalized_mutual_info_score(router_bin, gj_bin))

        tp = int(((router_bin == 1) & (gj_bin == 1)).sum())
        fp = int(((router_bin == 0) & (gj_bin == 1)).sum())
        fn = int(((router_bin == 1) & (gj_bin == 0)).sum())
        f1_vs_router = (2.0 * tp / max(1, 2 * tp + fp + fn))

        alignment[obj_name] = {
            "pearson_r_grad_vs_hnet_router": round(float(r_grad), 5),
            "spearman_rho_grad_vs_hnet_router": round(float(rho_grad), 5),
            "pearson_r_cosine_vs_hnet_router": round(float(r_cos), 5),
            "nmi_grad_vs_hnet_router": round(nmi_vs_router, 5),
            "f1_grad_vs_hnet_router": round(f1_vs_router, 5),
            "p_value": float(p_grad),
        }
    return alignment


@app.local_entrypoint()
def main():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    seeds = [42, 137, 2025]
    main_objectives = ["ntp", "hard_mtp", "soft_mtp", "hnet_soft_mtp"]

    jobs: List[Dict] = []
    # Main 4 x 3 = 12 runs
    for obj in main_objectives:
        for s in seeds:
            jobs.append({
                "objective": obj,
                "seed": s,
                "steps": 1200,
                "batch_size": 64,
                "seq_len": 256,
                "mtp_k": 4,
                "hnet_target_n": 4.0,
                "export_raw_signals": (s == 42),
            })

    # Ablation runs:
    # 1. hnet_ntp x 3 seeds (isolates H-Net without Soft-MTP)
    for s in seeds:
        jobs.append({
            "objective": "hnet_ntp",
            "seed": s,
            "steps": 1200,
            "batch_size": 64,
            "seq_len": 256,
            "mtp_k": 4,
            "hnet_target_n": 4.0,
            "export_raw_signals": (s == 42),
        })

    # 2. Horizon k ablation on soft_mtp (k=2, k=6)
    for k_val in (2, 6):
        jobs.append({
            "objective": "soft_mtp",
            "seed": 42,
            "steps": 1200,
            "batch_size": 64,
            "seq_len": 256,
            "mtp_k": k_val,
            "hnet_target_n": 4.0,
            "export_raw_signals": False,
        })

    # 3. Compression ratio N ablation on hnet_soft_mtp (N=2, N=6)
    for n_val in (2.0, 6.0):
        jobs.append({
            "objective": "hnet_soft_mtp",
            "seed": 42,
            "steps": 1200,
            "batch_size": 64,
            "seq_len": 256,
            "mtp_k": 4,
            "hnet_target_n": n_val,
            "export_raw_signals": False,
        })

    print(f"Launching {len(jobs)} GPU jobs in parallel on Modal A10G...", flush=True)
    raw_results = list(run_job.map(jobs))
    print(f"Completed all {len(raw_results)} jobs!", flush=True)

    # Separate main runs (k=4, N=4) and ablations
    main_runs = []
    ablation_runs = []
    seed42_for_align = {}
    vis_bundle = {}

    for r in raw_results:
        is_default_cfg = (r["mtp_k"] == 4 and abs(r["hnet_target_n"] - 4.0) < 1e-6)
        if is_default_cfg and r["objective"] in ("ntp", "hard_mtp", "soft_mtp", "hnet_soft_mtp", "hnet_ntp"):
            if r["seed"] == 42 and "alignment_signals" in r:
                seed42_for_align[r["objective"]] = r
                if r["objective"] in main_objectives:
                    vis_bundle[r["objective"]] = r["vis_trajectories"]
            if r["objective"] in main_objectives:
                main_runs.append(r)
            else:
                ablation_runs.append(r)
        else:
            ablation_runs.append(r)

    cross_alignment = _compute_cross_model_alignment(seed42_for_align)

    # Strip large raw alignment_signals before saving JSON
    def _clean_run(r: Dict) -> Dict:
        return {k: v for k, v in r.items() if k not in ("alignment_signals", "vis_trajectories")}

    # Aggregate summary by objective (for main 4 + hnet_ntp)
    grouped: Dict[str, List[Dict]] = {}
    for r in main_runs + [a for a in ablation_runs if a["objective"] == "hnet_ntp"]:
        grouped.setdefault(r["objective"], []).append(r)

    summary = {}
    for obj, runs in grouped.items():
        runs = sorted(runs, key=lambda x: x["seed"])
        has_router = "router_p" in runs[0]["final_metrics"]["boundary_signals"]
        summary[obj] = {
            "n_params": runs[0]["n_params"],
            "n_seeds": len(runs),
            "test_bpb": _mean_std_ci([r["final_metrics"]["test_bpb"] for r in runs]),
            "acc_t1": _mean_std_ci([r["final_metrics"]["lookahead_acc"]["t+1"] for r in runs]),
            "acc_t2": _mean_std_ci([r["final_metrics"]["lookahead_acc"]["t+2"] for r in runs]),
            "acc_t3": _mean_std_ci([r["final_metrics"]["lookahead_acc"]["t+3"] for r in runs]),
            "acc_t4": _mean_std_ci([r["final_metrics"]["lookahead_acc"]["t+4"] for r in runs]),
            "grad_f1": _mean_std_ci([r["final_metrics"]["boundary_signals"]["grad_jump"]["f1"] for r in runs]),
            "grad_f1_tol1": _mean_std_ci([r["final_metrics"]["boundary_signals"]["grad_jump"]["f1_tol1"] for r in runs]),
            "grad_nmi": _mean_std_ci([r["final_metrics"]["boundary_signals"]["grad_jump"]["nmi"] for r in runs]),
            "grad_auprc": _mean_std_ci([r["final_metrics"]["boundary_signals"]["grad_jump"]["auprc"] for r in runs]),
            "grad_auroc": _mean_std_ci([r["final_metrics"]["boundary_signals"]["grad_jump"]["auroc"] for r in runs]),
            "cosine_f1": _mean_std_ci([r["final_metrics"]["boundary_signals"]["cosine_jump"]["f1"] for r in runs]),
            "cosine_auprc": _mean_std_ci([r["final_metrics"]["boundary_signals"]["cosine_jump"]["auprc"] for r in runs]),
            "per_domain": {
                dom: {
                    "bpb": _mean_std_ci([r["final_metrics"]["per_domain"][dom]["bpb"] for r in runs]),
                    "grad_f1": _mean_std_ci([r["final_metrics"]["per_domain"][dom]["grad_f1"] for r in runs]),
                    "grad_nmi": _mean_std_ci([r["final_metrics"]["per_domain"][dom]["grad_nmi"] for r in runs]),
                    "primary_f1": _mean_std_ci([r["final_metrics"]["per_domain"][dom]["primary_f1"] for r in runs]),
                    "primary_nmi": _mean_std_ci([r["final_metrics"]["per_domain"][dom]["primary_nmi"] for r in runs]),
                }
                for dom in ("code", "math", "physics")
            },
        }
        if has_router:
            summary[obj]["router_f1"] = _mean_std_ci(
                [r["final_metrics"]["boundary_signals"]["router_p"]["f1"] for r in runs]
            )
            summary[obj]["router_f1_tol1"] = _mean_std_ci(
                [r["final_metrics"]["boundary_signals"]["router_p"]["f1_tol1"] for r in runs]
            )
            summary[obj]["router_nmi"] = _mean_std_ci(
                [r["final_metrics"]["boundary_signals"]["router_p"]["nmi"] for r in runs]
            )
            summary[obj]["router_auprc"] = _mean_std_ci(
                [r["final_metrics"]["boundary_signals"]["router_p"]["auprc"] for r in runs]
            )

    # Paired t-tests across the 3 matched seeds
    stat_tests = {
        "soft_mtp_vs_ntp_bpb": _paired_ttest(summary["soft_mtp"]["test_bpb"]["values"], summary["ntp"]["test_bpb"]["values"]),
        "soft_mtp_vs_hard_mtp_bpb": _paired_ttest(summary["soft_mtp"]["test_bpb"]["values"], summary["hard_mtp"]["test_bpb"]["values"]),
        "hnet_soft_mtp_vs_ntp_bpb": _paired_ttest(summary["hnet_soft_mtp"]["test_bpb"]["values"], summary["ntp"]["test_bpb"]["values"]),
        "hnet_soft_mtp_vs_hnet_ntp_bpb": _paired_ttest(summary["hnet_soft_mtp"]["test_bpb"]["values"], summary["hnet_ntp"]["test_bpb"]["values"]),
        "soft_mtp_vs_ntp_grad_f1": _paired_ttest(summary["soft_mtp"]["grad_f1"]["values"], summary["ntp"]["grad_f1"]["values"]),
        "soft_mtp_vs_hard_mtp_grad_f1": _paired_ttest(summary["soft_mtp"]["grad_f1"]["values"], summary["hard_mtp"]["grad_f1"]["values"]),
        "soft_mtp_vs_ntp_acc_t4": _paired_ttest(summary["soft_mtp"]["acc_t4"]["values"], summary["ntp"]["acc_t4"]["values"]),
        "soft_mtp_vs_hard_mtp_acc_t4": _paired_ttest(summary["soft_mtp"]["acc_t4"]["values"], summary["hard_mtp"]["acc_t4"]["values"]),
    }

    # Mean training dynamics per objective
    dynamics_summary = {}
    for obj, runs in grouped.items():
        n_steps = len(runs[0]["dynamics"])
        curve = []
        for i in range(n_steps):
            pt = {"step": runs[0]["dynamics"][i]["step"]}
            for key in ("test_bpb", "acc_t1", "acc_t2", "acc_t3", "acc_t4", "grad_f1", "grad_nmi", "grad_auprc"):
                vals = [r["dynamics"][i][key] for r in runs]
                pt[f"{key}_mean"] = round(float(np.mean(vals)), 5)
                pt[f"{key}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5)
            if "router_f1" in runs[0]["dynamics"][i]:
                for key in ("router_f1", "router_nmi", "router_auprc"):
                    vals = [r["dynamics"][i][key] for r in runs]
                    pt[f"{key}_mean"] = round(float(np.mean(vals)), 5)
                    pt[f"{key}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5)
            curve.append(pt)
        dynamics_summary[obj] = curve

    # Save master JSON
    full_payload = {
        "summary": summary,
        "stat_tests": stat_tests,
        "cross_model_alignment": cross_alignment,
        "dynamics": dynamics_summary,
        "main_runs": [_clean_run(r) for r in main_runs],
        "ablation_runs": [_clean_run(r) for r in ablation_runs],
    }
    with open(results_dir / "experiment_results.json", "w") as f:
        json.dump(full_payload, f, indent=2)

    # Save 3D visualization trajectories JSON
    with open(results_dir / "vis_trajectories.json", "w") as f:
        json.dump(vis_bundle, f, indent=2)

    # Save crisp CSV table of main + hnet_ntp summary
    with open(results_dir / "summary_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "objective", "n_params", "test_bpb_mean", "test_bpb_std",
            "acc_t1_mean", "acc_t2_mean", "acc_t3_mean", "acc_t4_mean",
            "grad_f1_mean", "grad_f1_std", "grad_nmi_mean", "grad_auprc_mean",
            "router_f1_mean", "router_nmi_mean", "router_auprc_mean",
        ])
        for obj in ("ntp", "hard_mtp", "soft_mtp", "hnet_ntp", "hnet_soft_mtp"):
            s = summary[obj]
            writer.writerow([
                obj, s["n_params"],
                f"{s['test_bpb']['mean']:.5f}", f"{s['test_bpb']['std']:.5f}",
                f"{s['acc_t1']['mean']:.5f}", f"{s['acc_t2']['mean']:.5f}",
                f"{s['acc_t3']['mean']:.5f}", f"{s['acc_t4']['mean']:.5f}",
                f"{s['grad_f1']['mean']:.5f}", f"{s['grad_f1']['std']:.5f}",
                f"{s['grad_nmi']['mean']:.5f}", f"{s['grad_auprc']['mean']:.5f}",
                f"{s['router_f1']['mean']:.5f}" if "router_f1" in s else "",
                f"{s['router_nmi']['mean']:.5f}" if "router_nmi" in s else "",
                f"{s['router_auprc']['mean']:.5f}" if "router_auprc" in s else "",
            ])

    print("\n=== HEADLINE SUMMARY ===")
    for obj in ("ntp", "hard_mtp", "soft_mtp", "hnet_ntp", "hnet_soft_mtp"):
        s = summary[obj]
        extra = f" | router_F1={s['router_f1']['mean']:.3f} router_NMI={s['router_nmi']['mean']:.3f}" if "router_f1" in s else ""
        print(
            f"{obj:14s} ({s['n_params']/1e6:.2f}M) | BPB={s['test_bpb']['mean']:.4f}±{s['test_bpb']['std']:.4f} "
            f"| t+1={s['acc_t1']['mean']:.3f} t+4={s['acc_t4']['mean']:.3f} "
            f"| grad_F1={s['grad_f1']['mean']:.3f} grad_NMI={s['grad_nmi']['mean']:.3f} grad_AUPRC={s['grad_auprc']['mean']:.3f}{extra}"
        )
    print("\n=== CROSS-MODEL ALIGNMENT vs H-NET ROUTER ===")
    for obj, al in cross_alignment.items():
        print(f"{obj:14s} | r={al['pearson_r_grad_vs_hnet_router']:.4f} | NMI={al['nmi_grad_vs_hnet_router']:.4f} | F1={al['f1_grad_vs_hnet_router']:.4f}")
