"""Single-run training and evaluation engine for Soft-MTP vs H-Net Dynamic Chunking."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.datasets import ByteCorpusSplit, DOMAIN_NAMES, build_datasets
from src.metrics import (
    compute_boundary_metrics,
    evaluate_model_full,
    extract_model_signals,
    extract_trajectory_sample,
    tune_threshold,
)
from src.models import ByteConceptTransformer, ModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lr_schedule(step: int, total_steps: int, base_lr: float, warmup_steps: int = 80) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_single_experiment(
    objective: str,
    seed: int,
    steps: int = 1200,
    batch_size: int = 64,
    seq_len: int = 256,
    d_model: int = 384,
    n_heads: int = 6,
    d_ff: int = 1536,
    n_layers: int = 6,
    mtp_k: int = 4,
    lambda_mtp: float = 0.5,
    hnet_target_n: float = 4.0,
    lambda_ratio: float = 0.05,
    base_lr: float = 6e-4,
    eval_interval: int = 200,
    export_raw_signals: bool = False,
) -> Dict:
    """Train one matched byte-level transformer and evaluate all metrics."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    splits = build_datasets(seq_len=seq_len, n_train=18000, n_val=900, n_test=1200)
    train_tokens = torch.from_numpy(splits["train"].tokens.astype(np.int64))
    n_train = train_tokens.size(0)

    cfg = ModelConfig(
        vocab_size=256,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        max_seq_len=seq_len,
        objective=objective,
        mtp_k=mtp_k,
        lambda_mtp=lambda_mtp,
        hnet_target_n=hnet_target_n,
        lambda_ratio=lambda_ratio,
    )
    model = ByteConceptTransformer(cfg).to(device)
    n_params = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)

    dynamics: List[Dict] = []
    t0 = time.time()
    rng = np.random.default_rng(seed + 999)

    def _quick_eval(step_num: int) -> Dict:
        val_sig = extract_model_signals(model, splits["val"], device, batch_size=32, max_samples=180)
        test_sig = extract_model_signals(model, splits["test"], device, batch_size=32, max_samples=240)
        val_bnd = splits["val"].boundaries[:180]
        test_bnd = splits["test"].boundaries[:240]

        th_g = tune_threshold(val_sig["grad_jump"], val_bnd)
        m_g = compute_boundary_metrics(test_sig["grad_jump"], test_bnd, th_g)
        rec = {
            "step": step_num,
            "elapsed_sec": round(time.time() - t0, 2),
            "test_bpb": round(test_sig["bpb_overall"], 5),
            "acc_t1": round(test_sig["lookahead_acc"][0], 5),
            "acc_t2": round(test_sig["lookahead_acc"][1], 5),
            "acc_t3": round(test_sig["lookahead_acc"][2], 5),
            "acc_t4": round(test_sig["lookahead_acc"][3], 5),
            "grad_f1": round(m_g["f1"], 5),
            "grad_nmi": round(m_g["nmi"], 5),
            "grad_auprc": round(m_g["auprc"], 5),
        }
        if "router_p" in test_sig:
            th_r = tune_threshold(val_sig["router_p"], val_bnd)
            m_r = compute_boundary_metrics(test_sig["router_p"], test_bnd, th_r)
            rec["router_f1"] = round(m_r["f1"], 5)
            rec["router_nmi"] = round(m_r["nmi"], 5)
            rec["router_auprc"] = round(m_r["auprc"], 5)
            rec["router_rate"] = round(float((test_sig["router_p"][:, 1:] >= 0.5).mean()), 5)
        return rec

    # Step 0 baseline
    dynamics.append(_quick_eval(0))

    model.train()
    for step in range(1, steps + 1):
        lr = _lr_schedule(step - 1, steps, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, n_train, size=batch_size)
        x = train_tokens[idx].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(x)
                loss = out["loss"]
        else:
            out = model(x)
            loss = out["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_interval == 0 or step == steps:
            snap = _quick_eval(step)
            dynamics.append(snap)
            print(
                f"[{objective} | seed={seed} | step={step:4d}/{steps}] "
                f"bpb={snap['test_bpb']:.4f} t+1={snap['acc_t1']:.3f} t+4={snap['acc_t4']:.3f} "
                f"grad_f1={snap['grad_f1']:.3f} grad_auprc={snap['grad_auprc']:.3f}"
                + (f" router_f1={snap['router_f1']:.3f}" if "router_f1" in snap else ""),
                flush=True,
            )
            model.train()

    # Full final evaluation on 600 val / 600 test sequences
    final_metrics, test_sig = evaluate_model_full(
        model, splits["val"], splits["test"], device, batch_size=32, max_eval=600
    )

    # Extract 3D visualization trajectories for 1 representative sequence per domain (112 bytes each)
    vis_trajectories = {}
    vis_len = 112
    for d_id, d_name in enumerate(DOMAIN_NAMES):
        idx_arr = np.where(splits["test"].domain_ids == d_id)[0]
        seq_idx = int(idx_arr[0])
        toks = splits["test"].tokens[seq_idx, :vis_len]
        bnds = splits["test"].boundaries[seq_idx, :vis_len]
        traj = extract_trajectory_sample(model, toks, device)
        vis_trajectories[d_name] = {
            "text": bytes(toks.tolist()).decode("utf-8", errors="replace"),
            "bytes": toks.tolist(),
            "gt_boundaries": bnds.tolist(),
            **traj,
        }

    result = {
        "objective": objective,
        "seed": seed,
        "n_params": n_params,
        "steps": steps,
        "mtp_k": mtp_k,
        "hnet_target_n": hnet_target_n,
        "elapsed_sec": round(time.time() - t0, 2),
        "final_metrics": final_metrics,
        "dynamics": dynamics,
        "vis_trajectories": vis_trajectories,
    }

    if export_raw_signals:
        # Compact float16 signals on first 180 test sequences for cross-model alignment analysis
        result["alignment_signals"] = {
            "grad_jump": test_sig["grad_jump"][:180].astype(np.float16).tolist(),
            "cosine_jump": test_sig["cosine_jump"][:180].astype(np.float16).tolist(),
            "router_p": (
                test_sig["router_p"][:180].astype(np.float16).tolist()
                if "router_p" in test_sig
                else None
            ),
        }

    return result
