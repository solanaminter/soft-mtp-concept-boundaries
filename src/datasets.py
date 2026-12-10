"""Deterministic structured corpora with exact byte-level concept boundaries.

Generates three rich, non-trivial byte-level domains:
  1. `code`: Syntactically valid Python programs with exact tokenize/AST concept boundaries.
  2. `math`: Multi-step symbolic calculus & algebra derivations with expression-tree boundaries.
  3. `physics`: Numerically simulated dynamical trajectories with event & state-block boundaries.

Train / val / test splits are strictly disjoint by deterministic RNG seed ranges.
"""

from __future__ import annotations

import io
import math
import random
import tokenize
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


DOMAIN_NAMES = ("code", "math", "physics")
DOMAIN_TO_ID = {name: idx for idx, name in enumerate(DOMAIN_NAMES)}


# ---------------------------------------------------------------------------
# 1. Structured Python Code Generator + Exact Token/AST Concept Boundaries
# ---------------------------------------------------------------------------

_VAR_POOLS = [
    ("alpha", "beta", "gamma", "delta", "omega"),
    ("state", "cache", "buffer", "window", "cursor"),
    ("nodes", "edges", "weights", "scores", "depths"),
    ("vel", "pos", "accel", "mass", "energy"),
    ("left", "right", "pivot", "stride", "offset"),
    ("tokens", "chunks", "logits", "hidden", "grads"),
    ("signal", "kernel", "phase", "spectrum", "filter_out"),
]

_FUNC_NAMES = [
    "compute_gradient",
    "smooth_trajectory",
    "partition_chunks",
    "evaluate_horizon",
    "integrate_step",
    "propagate_belief",
    "align_boundaries",
    "accumulate_flux",
    "dispatch_event",
    "normalize_window",
    "refine_estimate",
    "compress_stream",
]

_CLASS_NAMES = [
    "HorizonTracker",
    "ChunkRouter",
    "StateEstimator",
    "SpectralFilter",
    "BoundaryIndex",
    "TrajectoryBuffer",
]


def _generate_python_program(rng: random.Random) -> str:
    v0, v1, v2, v3, v4 = rng.choice(_VAR_POOLS)
    fn1, fn2 = rng.sample(_FUNC_NAMES, 2)
    cls_name = rng.choice(_CLASS_NAMES)
    k_val = rng.randint(2, 8)
    scale = round(rng.uniform(0.15, 2.75), 2)
    thresh = round(rng.uniform(0.2, 0.95), 2)
    bias = round(rng.uniform(-1.5, 1.5), 2)
    mode = rng.choice(["mean", "max", "l2", "entropy", "cosine"])
    template = rng.randint(0, 3)

    if template == 0:
        return (
            f"def {fn1}({v0}: list[float], {v1}: float = {scale}) -> float:\n"
            f"    {v2} = {bias}\n"
            f"    for idx, val in enumerate({v0}):\n"
            f"        {v3} = (val * {v1}) / (idx + {k_val})\n"
            f"        if abs({v3}) > {thresh}:\n"
            f"            {v2} += {v3} * 0.5\n"
            f"        else:\n"
            f"            {v2} -= {v3} * 0.25\n"
            f"    return round({v2}, 4)\n"
        )
    elif template == 1:
        return (
            f"class {cls_name}:\n"
            f"    def __init__(self, {v0}: int = {k_val}, {v1}: float = {scale}):\n"
            f"        self.{v0} = {v0}\n"
            f"        self.{v1} = {v1}\n"
            f"        self.{v2} = []\n"
            f"    def {fn2}(self, {v3}: float) -> bool:\n"
            f"        score = ({v3} - {bias}) * self.{v1}\n"
            f"        self.{v2}.append(score)\n"
            f"        return len(self.{v2}) >= self.{v0} and score > {thresh}\n"
        )
    elif template == 2:
        return (
            f"def {fn1}({v0}: dict[str, float], {v1}: str = '{mode}') -> dict[str, float]:\n"
            f"    {v2} = {{}}\n"
            f"    total = sum(abs(x) for x in {v0}.values()) + 1e-6\n"
            f"    for key, val in {v0}.items():\n"
            f"        weight = val / total if {v1} == '{mode}' else val * {scale}\n"
            f"        if weight >= {thresh}:\n"
            f"            {v2}[key] = weight + {bias}\n"
            f"    return {v2}\n"
        )
    else:
        return (
            f"def {fn2}({v0}: list[int], {v1}: int = {k_val}) -> list[tuple[int, float]]:\n"
            f"    {v2} = []\n"
            f"    acc = 0.0\n"
            f"    for pos in range(0, len({v0}), {v1}):\n"
            f"        chunk = {v0}[pos:pos + {v1}]\n"
            f"        acc = acc * {thresh} + sum(chunk) * {scale}\n"
            f"        {v2}.append((pos, acc + {bias}))\n"
            f"    return {v2}\n"
        )


def _code_boundaries(text: str) -> Tuple[bytes, np.ndarray]:
    """Compute exact byte-level concept boundaries using Python's tokenizer."""
    raw = text.encode("utf-8")
    n = len(raw)
    bounds = np.zeros(n, dtype=np.uint8)
    bounds[0] = 1

    # Map (line, col) -> byte offset
    lines = text.splitlines(keepends=True)
    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln.encode("utf-8")))

    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tokens:
            if tok.type in (
                tokenize.ENDMARKER,
                tokenize.ENCODING,
                tokenize.NL,
                tokenize.INDENT,
                tokenize.DEDENT,
            ):
                continue
            row, col = tok.start
            if 1 <= row <= len(lines):
                prefix_bytes = len(lines[row - 1][:col].encode("utf-8"))
                byte_pos = line_offsets[row - 1] + prefix_bytes
                if 0 <= byte_pos < n:
                    bounds[byte_pos] = 1
    except tokenize.TokenError:
        pass

    return raw, bounds


# ---------------------------------------------------------------------------
# 2. Symbolic Math Expressions + Exact Expression-Tree Concept Boundaries
# ---------------------------------------------------------------------------

def _generate_math_with_boundaries(rng: random.Random) -> Tuple[bytes, np.ndarray]:
    """Generate multi-step symbolic calculus/algebra derivations with exact boundaries."""
    parts: List[str] = []
    var = rng.choice(["x", "t", "u", "z"])
    kind = rng.randint(0, 3)

    if kind == 0:
        # Polynomial derivative: d/dx (a*x^p + b*x^q + c) = (a*p)*x^(p-1) + (b*q)*x^(q-1)
        a = rng.randint(2, 9)
        b = rng.randint(1, 9)
        c = rng.randint(1, 15)
        p = rng.randint(3, 6)
        q = rng.randint(2, p - 1)
        sign1 = rng.choice([" + ", " - "])
        sign2 = rng.choice([" + ", " - "])
        parts = [
            f"diff(",
            f"{a}*{var}^{p}",
            sign1,
            f"{b}*{var}^{q}",
            sign2,
            f"{c}",
            f", {var})",
            " => ",
            f"{a * p}*{var}^{p - 1}",
            sign1,
            f"{b * q}*{var}^{q - 1}",
            f" | deg={p - 1}\n",
        ]
    elif kind == 1:
        # Chain rule with trig/exp
        a = rng.randint(2, 8)
        b = rng.randint(2, 7)
        c = rng.randint(1, 5)
        fn_name, dfn_name, dsign = rng.choice([
            ("sin", "cos", ""),
            ("cos", "sin", "-"),
            ("exp", "exp", ""),
        ])
        parts = [
            "chain(",
            f"{a}*{fn_name}(",
            f"{b}*{var}^{c}",
            "), ",
            f"{var})",
            " => ",
            f"{dsign}{a * b * c}*{var}^{c - 1}",
            "*",
            f"{dfn_name}(",
            f"{b}*{var}^{c}",
            ")\n",
        ]
    elif kind == 2:
        # Definite integral of monomial sum
        a = rng.randint(1, 6) * 2
        b = rng.randint(1, 5) * 3
        lo = rng.randint(0, 2)
        hi = lo + rng.randint(1, 3)
        # int(a*x + b*x^2) = (a/2)*x^2 + (b/3)*x^3
        val_hi = (a // 2) * (hi ** 2) + (b // 3) * (hi ** 3)
        val_lo = (a // 2) * (lo ** 2) + (b // 3) * (lo ** 3)
        res = val_hi - val_lo
        parts = [
            f"int[{lo},{hi}](",
            f"{a}*{var}",
            " + ",
            f"{b}*{var}^2",
            f", d{var})",
            " => ",
            f"[{a // 2}*{var}^2",
            " + ",
            f"{b // 3}*{var}^3]",
            f" = {res}\n",
        ]
    else:
        # 2x2 Matrix determinant & trace identity
        m00 = rng.randint(-6, 8)
        m01 = rng.randint(-6, 8)
        m10 = rng.randint(-6, 8)
        m11 = rng.randint(-6, 8)
        tr = m00 + m11
        det = m00 * m11 - m01 * m10
        parts = [
            "mat2(",
            f"[{m00},{m01}];",
            f"[{m10},{m11}]",
            ")",
            " => ",
            f"tr={tr}",
            ", ",
            f"det={det}",
            ", ",
            f"char({var})=",
            f"{var}^2",
            f"{'+' if -tr >= 0 else ''}{-tr}*{var}",
            f"{'+' if det >= 0 else ''}{det}\n",
        ]

    raw_chunks = [p.encode("utf-8") for p in parts]
    raw = b"".join(raw_chunks)
    bounds = np.zeros(len(raw), dtype=np.uint8)
    offset = 0
    for chunk in raw_chunks:
        if offset < len(raw):
            bounds[offset] = 1
        offset += len(chunk)
    return raw, bounds


# ---------------------------------------------------------------------------
# 3. Symbolic Physics Trajectories + Exact Event/State-Block Boundaries
# ---------------------------------------------------------------------------

def _generate_physics_with_boundaries(rng: random.Random) -> Tuple[bytes, np.ndarray]:
    """Simulate a physical system and serialize with exact event/state boundaries."""
    parts: List[str] = []
    scenario = rng.randint(0, 2)

    if scenario == 0:
        # Bouncing projectile with restitution & gravity
        x = rng.uniform(0.5, 4.0)
        v = rng.uniform(-1.5, 2.5)
        g = rng.uniform(8.5, 10.5)
        e = rng.uniform(0.65, 0.92)
        dt = 0.2
        parts.append(f"SIM:BOUNCE|g={g:.1f}|e={e:.2f}\n")
        for step in range(4):
            t = step * dt
            event = "FALL" if v < 0 else "RISE"
            x_next = x + v * dt - 0.5 * g * dt * dt
            v_next = v - g * dt
            if x_next <= 0.0:
                x_next = abs(x_next) * e
                v_next = abs(v_next) * e
                event = "IMPACT"
            parts.extend([
                f"t={t:.1f}|",
                f"x={x:+.2f},",
                f"v={v:+.2f}|",
                f"{event}\n",
            ])
            x, v = x_next, v_next
    elif scenario == 1:
        # Damped harmonic oscillator with zero-crossing events
        x = rng.uniform(0.8, 2.5) * rng.choice([-1.0, 1.0])
        v = rng.uniform(-1.0, 1.0)
        omega = rng.uniform(1.5, 3.2)
        zeta = rng.uniform(0.08, 0.35)
        dt = 0.25
        parts.append(f"SIM:OSC|w={omega:.2f}|z={zeta:.2f}\n")
        for step in range(4):
            t = step * dt
            a = -2.0 * zeta * omega * v - (omega ** 2) * x
            x_next = x + v * dt + 0.5 * a * dt * dt
            v_next = v + a * dt
            if x * x_next <= 0.0:
                event = "ZEROX"
            elif abs(v_next) < 0.25:
                event = "PEAK"
            else:
                event = "SWING"
            parts.extend([
                f"t={t:.2f}|",
                f"x={x:+.2f},",
                f"v={v:+.2f}|",
                f"{event}\n",
            ])
            x, v = x_next, v_next
    else:
        # 1D two-body elastic collision
        m1 = round(rng.uniform(1.0, 4.0), 1)
        m2 = round(rng.uniform(1.0, 4.0), 1)
        x1, x2 = 0.0, round(rng.uniform(1.5, 3.5), 2)
        v1 = round(rng.uniform(1.2, 3.0), 2)
        v2 = round(rng.uniform(-2.0, 0.5), 2)
        dt = 0.3
        parts.append(f"SIM:COLLIDE|m1={m1:.1f},m2={m2:.1f}\n")
        for step in range(4):
            t = step * dt
            x1_n = x1 + v1 * dt
            x2_n = x2 + v2 * dt
            if x1_n >= x2_n:
                u1 = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2)
                u2 = ((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2)
                v1, v2 = u1, u2
                mid = 0.5 * (x1_n + x2_n)
                x1_n, x2_n = mid - 0.05, mid + 0.05
                event = "HIT"
            else:
                event = "DRIFT" if v1 <= v2 else "CLOSE"
            parts.extend([
                f"t={t:.1f}|",
                f"d={x2 - x1:.2f},",
                f"v1={v1:+.2f},",
                f"v2={v2:+.2f}|",
                f"{event}\n",
            ])
            x1, x2 = x1_n, x2_n

    raw_chunks = [p.encode("utf-8") for p in parts]
    raw = b"".join(raw_chunks)
    bounds = np.zeros(len(raw), dtype=np.uint8)
    offset = 0
    for chunk in raw_chunks:
        if offset < len(raw):
            bounds[offset] = 1
        offset += len(chunk)
    return raw, bounds


def generate_domain_sample(domain: str, rng: random.Random) -> Tuple[bytes, np.ndarray]:
    if domain == "code":
        return _code_boundaries(_generate_python_program(rng))
    elif domain == "math":
        return _generate_math_with_boundaries(rng)
    elif domain == "physics":
        return _generate_physics_with_boundaries(rng)
    else:
        raise ValueError(f"Unknown domain: {domain}")


@dataclass
class ByteCorpusSplit:
    tokens: np.ndarray       # shape [N_seq, seq_len], uint8
    boundaries: np.ndarray   # shape [N_seq, seq_len], uint8 (0 or 1)
    domain_ids: np.ndarray   # shape [N_seq], int64


def build_split(
    num_sequences: int,
    seq_len: int,
    seed: int,
    domains: Tuple[str, ...] = DOMAIN_NAMES,
) -> ByteCorpusSplit:
    """Build a deterministic split of fixed-length byte sequences + exact boundaries."""
    rng = random.Random(seed)
    tokens = np.zeros((num_sequences, seq_len), dtype=np.uint8)
    boundaries = np.zeros((num_sequences, seq_len), dtype=np.uint8)
    domain_ids = np.zeros(num_sequences, dtype=np.int64)

    for i in range(num_sequences):
        domain = domains[i % len(domains)]
        domain_ids[i] = DOMAIN_TO_ID[domain]

        buf_tok = bytearray()
        buf_bnd = bytearray()
        while len(buf_tok) < seq_len:
            raw, bnd = generate_domain_sample(domain, rng)
            buf_tok.extend(raw)
            buf_bnd.extend(bnd.tolist())
            # Separator newline between independent samples
            buf_tok.append(ord("\n"))
            buf_bnd.append(1)

        tokens[i] = np.frombuffer(bytes(buf_tok[:seq_len]), dtype=np.uint8)
        boundaries[i] = np.frombuffer(bytes(buf_bnd[:seq_len]), dtype=np.uint8)
        boundaries[i, 0] = 1

    return ByteCorpusSplit(tokens=tokens, boundaries=boundaries, domain_ids=domain_ids)


def build_datasets(
    seq_len: int = 256,
    n_train: int = 18000,
    n_val: int = 1200,
    n_test: int = 1800,
) -> Dict[str, ByteCorpusSplit]:
    """Build strictly disjoint train / val / test splits across all 3 domains."""
    return {
        "train": build_split(n_train, seq_len=seq_len, seed=10001),
        "val": build_split(n_val, seq_len=seq_len, seed=20002),
        "test": build_split(n_test, seq_len=seq_len, seed=30003),
    }


if __name__ == "__main__":
    splits = build_datasets(seq_len=256, n_train=30, n_val=15, n_test=15)
    for name, sp in splits.items():
        rate = sp.boundaries.mean()
        print(f"{name}: tokens={sp.tokens.shape}, boundary_rate={rate:.3f}")
    for d_id, d_name in enumerate(DOMAIN_NAMES):
        idx = np.where(splits["test"].domain_ids == d_id)[0][0]
        txt = bytes(splits["test"].tokens[idx].tolist()).decode("utf-8", errors="replace")
        bnd_rate = splits["test"].boundaries[idx].mean()
        print(f"\n--- Sample [{d_name}] (bnd_rate={bnd_rate:.3f}) ---\n{txt[:220]}")
