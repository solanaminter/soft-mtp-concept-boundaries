# Where Do Transformers Think a Concept Ends?

**Soft Multi-Token Prediction Gradients vs. Dynamic Byte-Chunking Boundaries**

> **Core Question:** Does the one-line Soft Multi-Token Prediction free KL self-distillation trick (`h_ntp += h_mtp.detach() - h_mtp`) merely improve bits-per-byte (BPB) and multi-step lookahead accuracy, or does it also sharpen latent gradient discontinuities so they align with semantic concept boundaries—and how does that compare against H-Net-style learned dynamic byte-chunking?

📄 **[Read the Compiled Paper (`paper/main.pdf`)](paper/main.pdf)** · 🌐 **[Interactive Three.js Research Blog (`blog/`)](blog/)** · 📊 **[Raw Executed Results (`results/`)](results/)**

---

## Headline Results (19 Modal A10G GPU Runs, 3 Seeds, ~17M Params)

All models are matched byte-level Transformers (SwiGLU, RoPE, RMSNorm, 6 backbone layers + 1 MTP trunk, `17.0M–17.5M` params) trained on a multi-domain corpus of **structured Python code** (exact `tokenize`/AST boundaries), **symbolic calculus & algebra** (expression-tree boundaries), and **simulated physics trajectories** (collision/bounce/oscillator event boundaries) across 3 seeds (`42, 137, 2025`).

| Model | Params | Test BPB ↓ | Acc `t+1` ↑ | Acc `t+4` ↑ | Grad-Jump F1 ↑ | Grad `F1±1` ↑ | Grad AUPRC ↑ | Cosine-Jump F1 ↑ | Router F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NTP** | 17.01M | 0.2778 ± 0.0012 | 91.52% | 84.07% | 0.2665 | 0.6111 | 0.1960 | 0.3447 | — |
| **Hard-MTP (`k=4`)** | 17.01M | **0.2714** ± 0.0013 | **91.65%** | **87.50%** | 0.2606 | 0.6072 | 0.1965 | 0.3422 | — |
| **Soft-MTP (`k=4`)** | 17.01M | 0.2734 ± **0.0004** | 91.63% | 87.49% | **0.3018** | 0.6349 | **0.2233** | 0.3399 | — |
| **H-Net + NTP (`N=4`)** | 17.46M | 0.2871 ± 0.0016 | 91.28% | 84.10% | 0.2731 | 0.6291 | 0.1949 | 0.3113 | **0.3128** |
| **H-Net + Soft-MTP (`N=4`)** | 17.46M | 0.2807 ± **0.0003** | 91.45% | 87.23% | 0.2983 | **0.6536** | 0.2185 | **0.3588** | 0.3045 |

### Key Empirical Findings
1. **BPB & Variance Stabilization:** Adding `h_ntp += h_mtp.detach() - h_mtp` significantly reduces test BPB over NTP (`−0.0043 BPB, p = 0.0136`) and over H-Net+NTP (`−0.0064 BPB, p = 0.0154`), while cutting cross-seed BPB standard deviation by **3–5×** (`0.0003–0.0004` vs `0.0012–0.0016`).
2. **Soft-MTP Uniquely Sharpens Latent Gradient Boundaries:** Hard-MTP gains `+3.43 pp` on `t+4` lookahead without sharpening gradient boundaries (`0.2606` vs NTP `0.2665`). Soft-MTP matches `t+4` accuracy (`87.49%`, `+3.42 pp` over NTP, `p = 0.0023`) while boosting **latent gradient-jump F1 by `+4.12 pp` over Hard-MTP (`p = 0.0175`)**, including **`+9.7 pp` on Code AST** (`0.409` vs `0.312`) and **`+53%` relative on Physics events** (`0.210` vs `0.137`).
3. **Phase Offset & Early/Late Complementarity:** Combining H-Net Dynamic Chunking + Soft-MTP yields the highest representation `cosine_jump` F1 (`0.3588`) and highest `±1`-byte gradient F1 (`0.6536`). Meanwhile, exact-byte NMI remains near zero (`0.001–0.002`) due to a `±1`-byte boundary phase offset, and early layer-2 H-Net routers align more closely with raw NTP gradients (`r = 0.296`) than with final-layer Soft-MTP gradients (`r = 0.126`), indicating complementary early vs. late concept segmentation.

---

## Figures

![Main 3-Seed Benchmark Comparison](figures/fig1_main_comparison.png)

![Training Dynamics](figures/fig2_training_dynamics.png)

![Per-Domain Breakdown and Ablations](figures/fig3_domain_and_ablations.png)

![Byte-Level Concept-Boundary Anatomy](figures/fig4_boundary_anatomy.png)

---

## Repository Structure

```text
├── modal_run.py              # Parallel Modal A10G orchestrator (main 3-seed runs + ablations)
├── src/
│   ├── datasets.py           # Structured Code (AST), Math (Expr), and Physics (Events) byte corpora
│   ├── models.py             # Matched NTP, Hard-MTP, Soft-MTP, H-Net+NTP, and H-Net+Soft-MTP
│   ├── metrics.py            # BPB, t+1..t+4 lookahead, grad/cosine/router F1, NMI, AUPRC, 3D exports
│   ├── experiment.py         # Single-run bf16 training & dynamics evaluation engine
│   └── make_figures.py       # Reproducible 300 DPI PNG + SVG figure generator
├── results/
│   ├── experiment_results.json
│   ├── vis_trajectories.json
│   └── summary_table.csv
├── figures/                  # 4 publication figures (PNG + SVG)
├── paper/
│   ├── main.tex              # Full LaTeX manuscript
│   ├── references.bib        # BibTeX citations
│   └── main.pdf              # Compiled 6-page PDF
├── blog/                     # Vercel-ready React + Tailwind + Three.js interactive research blog
└── vercel.json               # Root Vercel build config pointing to blog/dist
```

---

## How to Reproduce

### 1. Run GPU Experiments on Modal
```bash
pip install -r requirements.txt
modal run modal_run.py
```

### 2. Regenerate Figures & Paper PDF
```bash
python3 src/make_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

### 3. Run Interactive Three.js Blog Locally
```bash
cd blog
npm install
npm run dev
```
