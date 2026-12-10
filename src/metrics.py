"""Evaluation metrics for language modeling, multi-step lookahead, and concept-boundary alignment."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, normalized_mutual_info_score, roc_auc_score

from src.datasets import ByteCorpusSplit, DOMAIN_NAMES
from src.models import ByteConceptTransformer


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray, tolerance: int = 0) -> float:
    """Compute F1 between binary boundary arrays [N, T] with optional ±tolerance bytes."""
    if tolerance == 0:
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    # Tolerance-aware matching per sequence
    tp_p = 0
    tp_r = 0
    n_pred = int(y_pred.sum())
    n_true = int(y_true.sum())
    if n_pred == 0 or n_true == 0:
        return 0.0
    T = y_true.shape[1]
    for i in range(y_true.shape[0]):
        t_idx = np.where(y_true[i] == 1)[0]
        p_idx = np.where(y_pred[i] == 1)[0]
        if len(t_idx) == 0 or len(p_idx) == 0:
            continue
        # For each pred, check if any true within tolerance
        dist = np.abs(p_idx[:, None] - t_idx[None, :])
        tp_p += int((dist.min(axis=1) <= tolerance).sum())
        tp_r += int((dist.min(axis=0) <= tolerance).sum())
    prec = tp_p / max(1, n_pred)
    rec = tp_r / max(1, n_true)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def tune_threshold(scores: np.ndarray, targets: np.ndarray) -> float:
    """Find threshold maximizing exact F1 on validation split (skipping position 0)."""
    s = scores[:, 1:].reshape(-1)
    y = targets[:, 1:].reshape(-1)
    quantiles = np.linspace(0.55, 0.92, 25)
    cands = np.quantile(s, quantiles)
    best_th = float(cands[len(cands) // 2])
    best_f1 = -1.0
    for th in cands:
        pred = (scores >= th).astype(np.uint8)
        pred[:, 0] = 1
        f1 = _binary_f1(targets[:, 1:], pred[:, 1:], tolerance=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def compute_boundary_metrics(
    scores: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute F1, ±1 F1, NMI, AUPRC, and AUROC on [N, T] arrays (positions >= 1)."""
    s_flat = scores[:, 1:].reshape(-1)
    y_flat = targets[:, 1:].reshape(-1)
    pred = (scores >= threshold).astype(np.uint8)
    pred[:, 0] = 1
    p_flat = pred[:, 1:].reshape(-1)

    f1_exact = _binary_f1(targets[:, 1:], pred[:, 1:], tolerance=0)
    f1_tol1 = _binary_f1(targets[:, 1:], pred[:, 1:], tolerance=1)
    nmi = float(normalized_mutual_info_score(y_flat, p_flat))
    auprc = float(average_precision_score(y_flat, s_flat))
    auroc = float(roc_auc_score(y_flat, s_flat))
    pred_rate = float(p_flat.mean())
    return {
        "f1": f1_exact,
        "f1_tol1": f1_tol1,
        "nmi": nmi,
        "auprc": auprc,
        "auroc": auroc,
        "pred_rate": pred_rate,
        "threshold": float(threshold),
    }


def extract_model_signals(
    model: ByteConceptTransformer,
    split: ByteCorpusSplit,
    device: torch.device,
    batch_size: int = 32,
    max_samples: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Run model on split and extract BPB, lookahead hits, gradient jumps, cosine jumps, router_p."""
    model.eval()
    N = len(split.tokens) if max_samples is None else min(max_samples, len(split.tokens))
    T = split.tokens.shape[1]

    bpb_per_tok = np.zeros((N, T), dtype=np.float32)
    lookahead_acc_counts = np.zeros(4, dtype=np.float64)
    lookahead_totals = np.zeros(4, dtype=np.float64)
    grad_jump = np.zeros((N, T), dtype=np.float32)
    grad_norm = np.zeros((N, T), dtype=np.float32)
    cosine_jump = np.zeros((N, T), dtype=np.float32)
    entropy_arr = np.zeros((N, T), dtype=np.float32)
    router_p_arr = np.zeros((N, T), dtype=np.float32) if model.is_hnet else None

    inv_ln2 = 1.0 / math.log(2.0)

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        x = torch.from_numpy(split.tokens[start:end].astype(np.int64)).to(device)
        B_cur = x.size(0)

        # Enable grad wrt hidden state h_base to measure latent gradient discontinuity
        with torch.enable_grad():
            out = model(x, return_hidden=True)
            h_base = out["h_base"]
            h_base.retain_grad()
            loss_ntp = out["loss_ntp"]

            # Compute exact per-position gradient d(loss_ntp) / d(h_base)
            # We use autograd.grad directly on the scalar loss_ntp wrt h_base (clean & fast!)
            g = torch.autograd.grad(
                loss_ntp * (B_cur * (T - 1)),
                h_base,
                retain_graph=False,
                create_graph=False,
            )[0].detach().float()  # [B, T, D]

        with torch.no_grad():
            logits_ntp = out["logits_ntp"].detach().float()  # [B, T, V]
            h_ntp = out["h_ntp"].detach().float()

            # Per-byte BPB: position t receives surprise of predicting byte t from t-1
            ce_tok = F.cross_entropy(
                logits_ntp[:, :-1].reshape(-1, logits_ntp.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="none",
            ).view(B_cur, T - 1)
            bpb_per_tok[start:end, 1:] = (ce_tok * inv_ln2).cpu().numpy()
            bpb_per_tok[start:end, 0] = bpb_per_tok[start:end, 1]

            # Predictive entropy at each position
            probs = F.softmax(logits_ntp, dim=-1)
            ent = -(probs * (probs.clamp(min=1e-9).log())).sum(dim=-1) * inv_ln2
            entropy_arr[start:end] = ent.cpu().numpy()

            # Multi-step lookahead accuracy (t+1..t+4)
            pred_t1 = logits_ntp[:, :-1].argmax(dim=-1)
            lookahead_acc_counts[0] += float((pred_t1 == x[:, 1:]).sum().item())
            lookahead_totals[0] += float(pred_t1.numel())

            for idx, logits_j in enumerate(out["logits_mtp_future"][:3]):
                shift = idx + 2
                pred_j = logits_j[:, :-shift].argmax(dim=-1)
                lookahead_acc_counts[idx + 1] += float((pred_j == x[:, shift:]).sum().item())
                lookahead_totals[idx + 1] += float(pred_j.numel())

            # Latent gradient norm & gradient discontinuity aligned to byte t
            # Note: g[:, t-1] is gradient of predicting byte t; boundary at byte t corresponds to
            # discontinuity between g[:, t-1] and g[:, t-2], or norm spike at g[:, t-1].
            gn = g.norm(dim=-1)  # [B, T]
            g_diff = (g[:, 1:] - g[:, :-1]).norm(dim=-1)
            g_denom = gn[:, 1:] + gn[:, :-1] + 1e-6
            gj = torch.zeros_like(gn)
            # Discontinuity entering byte t (t >= 1)
            gj[:, 1:] = g_diff / g_denom
            gj[:, 0] = 1.0
            grad_jump[start:end] = gj.cpu().numpy()
            grad_norm[start:end] = gn.cpu().numpy()

            # Latent representation cosine jump: 0.5 * (1 - cos(h_t, h_{t-1}))
            h_normed = F.normalize(h_ntp, dim=-1)
            cj = torch.zeros((B_cur, T), device=device, dtype=torch.float32)
            cj[:, 1:] = 0.5 * (1.0 - (h_normed[:, 1:] * h_normed[:, :-1]).sum(dim=-1))
            cj[:, 0] = 1.0
            cosine_jump[start:end] = cj.cpu().numpy()

            if router_p_arr is not None and "router_p" in out:
                router_p_arr[start:end] = out["router_p"].detach().float().cpu().numpy()

    lookahead_acc = (lookahead_acc_counts / np.maximum(1.0, lookahead_totals)).tolist()

    result = {
        "bpb_per_tok": bpb_per_tok,
        "bpb_overall": float(bpb_per_tok[:, 1:].mean()),
        "lookahead_acc": lookahead_acc,  # [t+1, t+2, t+3, t+4]
        "grad_jump": grad_jump,
        "grad_norm": grad_norm,
        "cosine_jump": cosine_jump,
        "entropy": entropy_arr,
    }
    if router_p_arr is not None:
        result["router_p"] = router_p_arr
    return result


def evaluate_model_full(
    model: ByteConceptTransformer,
    val_split: ByteCorpusSplit,
    test_split: ByteCorpusSplit,
    device: torch.device,
    batch_size: int = 32,
    max_eval: int = 600,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """Evaluate model on val (for threshold tuning) and test (for final metrics)."""
    val_sig = extract_model_signals(model, val_split, device, batch_size=batch_size, max_samples=max_eval)
    test_sig = extract_model_signals(model, test_split, device, batch_size=batch_size, max_samples=max_eval)

    n_val = val_sig["bpb_per_tok"].shape[0]
    n_test = test_sig["bpb_per_tok"].shape[0]
    val_bnd = val_split.boundaries[:n_val]
    test_bnd = test_split.boundaries[:n_test]
    test_dom = test_split.domain_ids[:n_test]

    # Evaluate each boundary signal type: grad_jump, cosine_jump, entropy, and (if H-Net) router_p
    signal_metrics: Dict[str, Dict[str, float]] = {}
    for sig_name in ("grad_jump", "cosine_jump", "entropy"):
        th = tune_threshold(val_sig[sig_name], val_bnd)
        signal_metrics[sig_name] = compute_boundary_metrics(test_sig[sig_name], test_bnd, th)

    if "router_p" in test_sig:
        # Evaluate H-Net router both at its natural 0.5 threshold and val-tuned threshold
        signal_metrics["router_p_natural"] = compute_boundary_metrics(test_sig["router_p"], test_bnd, 0.5)
        th_r = tune_threshold(val_sig["router_p"], val_bnd)
        signal_metrics["router_p"] = compute_boundary_metrics(test_sig["router_p"], test_bnd, th_r)

    # Per-domain breakdown
    per_domain: Dict[str, Dict[str, float]] = {}
    primary_sig = "router_p" if "router_p" in test_sig else "grad_jump"
    primary_th = signal_metrics[primary_sig]["threshold"]
    grad_th = signal_metrics["grad_jump"]["threshold"]

    for d_id, d_name in enumerate(DOMAIN_NAMES):
        mask = test_dom == d_id
        if mask.sum() == 0:
            continue
        d_bpb = float(test_sig["bpb_per_tok"][mask, 1:].mean())
        d_grad = compute_boundary_metrics(test_sig["grad_jump"][mask], test_bnd[mask], grad_th)
        d_prim = compute_boundary_metrics(test_sig[primary_sig][mask], test_bnd[mask], primary_th)
        per_domain[d_name] = {
            "bpb": d_bpb,
            "grad_f1": d_grad["f1"],
            "grad_nmi": d_grad["nmi"],
            "grad_auprc": d_grad["auprc"],
            "primary_f1": d_prim["f1"],
            "primary_nmi": d_prim["nmi"],
            "primary_auprc": d_prim["auprc"],
        }

    metrics = {
        "test_bpb": test_sig["bpb_overall"],
        "lookahead_acc": {
            "t+1": test_sig["lookahead_acc"][0],
            "t+2": test_sig["lookahead_acc"][1],
            "t+3": test_sig["lookahead_acc"][2],
            "t+4": test_sig["lookahead_acc"][3],
        },
        "boundary_signals": signal_metrics,
        "per_domain": per_domain,
    }
    return metrics, test_sig


def extract_trajectory_sample(
    model: ByteConceptTransformer,
    tokens_1d: np.ndarray,
    device: torch.device,
) -> Dict[str, List]:
    """Extract per-byte signals + multi-step lookahead probabilities for 3D visualization."""
    model.eval()
    x = torch.from_numpy(tokens_1d.astype(np.int64)).unsqueeze(0).to(device)  # [1, T]
    T = x.size(1)
    inv_ln2 = 1.0 / math.log(2.0)

    with torch.enable_grad():
        out = model(x, return_hidden=True)
        h_base = out["h_base"]
        g = torch.autograd.grad(out["loss_ntp"] * (T - 1), h_base)[0].detach().float()[0]  # [T, D]

    with torch.no_grad():
        logits_ntp = out["logits_ntp"].detach().float()[0]  # [T, V]
        h_ntp = out["h_ntp"].detach().float()[0]

        ce = F.cross_entropy(logits_ntp[:-1], x[0, 1:], reduction="none") * inv_ln2
        bpb = [float(ce[0].item())] + [float(v) for v in ce.cpu().tolist()]

        # Lookahead probabilities of the actual future tokens at horizons t+1..t+4
        probs_t1 = F.softmax(logits_ntp, dim=-1)
        probs_future = [probs_t1] + [F.softmax(lj.detach().float()[0], dim=-1) for lj in out["logits_mtp_future"][:3]]

        lookahead_conf = []  # [T, 4]
        lookahead_hit = []   # [T, 4]
        for t in range(T):
            confs = []
            hits = []
            for h_idx, p_mat in enumerate(probs_future):
                shift = h_idx + 1
                if t + shift < T:
                    target_tok = int(tokens_1d[t + shift])
                    confs.append(round(float(p_mat[t, target_tok].item()), 4))
                    hits.append(int(p_mat[t].argmax().item() == target_tok))
                else:
                    confs.append(0.0)
                    hits.append(0)
            lookahead_conf.append(confs)
            lookahead_hit.append(hits)

        gn = g.norm(dim=-1)
        gj = torch.zeros(T, device=device)
        gj[1:] = (g[1:] - g[:-1]).norm(dim=-1) / (gn[1:] + gn[:-1] + 1e-6)
        gj[0] = 1.0

        hn = F.normalize(h_ntp, dim=-1)
        cj = torch.zeros(T, device=device)
        cj[1:] = 0.5 * (1.0 - (hn[1:] * hn[:-1]).sum(dim=-1))
        cj[0] = 1.0

        router_p = None
        if "router_p" in out:
            router_p = [round(float(v), 4) for v in out["router_p"][0].detach().float().cpu().tolist()]

    return {
        "bpb": [round(v, 4) for v in bpb],
        "grad_jump": [round(float(v), 4) for v in gj.cpu().tolist()],
        "cosine_jump": [round(float(v), 4) for v in cj.cpu().tolist()],
        "lookahead_conf": lookahead_conf,
        "lookahead_hit": lookahead_hit,
        "router_p": router_p,
    }
