import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { FileText, Github, Cpu, Activity, Sparkles, ArrowUpDown, ExternalLink } from 'lucide-react';
import TokenHorizonScene from './components/TokenHorizonScene.jsx';
import experimentData from './data/experimentData.json';

const MODEL_COLORS = {
  ntp: '#94a3b8',
  hard_mtp: '#f59e0b',
  soft_mtp: '#22d3ee',
  hnet_ntp: '#a855f7',
  hnet_soft_mtp: '#f472b6',
};

const MODEL_LABELS = {
  ntp: 'NTP',
  hard_mtp: 'Hard-MTP',
  soft_mtp: 'Soft-MTP',
  hnet_ntp: 'H-Net+NTP',
  hnet_soft_mtp: 'H-Net+Soft-MTP',
};

const ORDER = ['ntp', 'hard_mtp', 'soft_mtp', 'hnet_ntp', 'hnet_soft_mtp'];

export default function App() {
  const { summary, stat_tests, cross_model_alignment, dynamics, ablation_runs, main_runs_seed42, vis_trajectories } =
    experimentData;

  const [dynMetric, setDynMetric] = useState('grad_f1');
  const [sortCol, setSortCol] = useState('grad_f1');
  const [sortAsc, setSortAsc] = useState(false);

  // Build Recharts Lookahead data
  const lookaheadData = useMemo(() => {
    return ['t+1', 't+2', 't+3', 't+4'].map((h, idx) => {
      const key = `acc_t${idx + 1}`;
      return {
        horizon: h,
        NTP: +(summary.ntp[key].mean * 100).toFixed(2),
        'Hard-MTP': +(summary.hard_mtp[key].mean * 100).toFixed(2),
        'Soft-MTP': +(summary.soft_mtp[key].mean * 100).toFixed(2),
        'H-Net+Soft-MTP': +(summary.hnet_soft_mtp[key].mean * 100).toFixed(2),
      };
    });
  }, [summary]);

  // Build Recharts Dynamics data (steps >= 200)
  const dynamicsData = useMemo(() => {
    const steps = dynamics.ntp.filter((p) => p.step >= 200).map((p) => p.step);
    return steps.map((step) => {
      const row = { step };
      ORDER.forEach((k) => {
        const pt = dynamics[k].find((p) => p.step === step);
        if (pt) {
          row[MODEL_LABELS[k]] = +(pt[`${dynMetric}_mean`] ?? 0).toFixed(4);
        }
      });
      return row;
    });
  }, [dynamics, dynMetric]);

  // Build Per-Domain bar chart data
  const domainData = useMemo(() => {
    return [
      { id: 'code', name: 'Code (AST)' },
      { id: 'math', name: 'Math (Expr)' },
      { id: 'physics', name: 'Physics (Events)' },
    ].map(({ id, name }) => ({
      domain: name,
      NTP: +summary.ntp.per_domain[id].grad_f1.mean.toFixed(3),
      'Hard-MTP': +summary.hard_mtp.per_domain[id].grad_f1.mean.toFixed(3),
      'Soft-MTP': +summary.soft_mtp.per_domain[id].grad_f1.mean.toFixed(3),
      'H-Net+Soft-MTP': +summary.hnet_soft_mtp.per_domain[id].grad_f1.mean.toFixed(3),
    }));
  }, [summary]);

  // Sortable main table rows
  const tableRows = useMemo(() => {
    const rows = ORDER.map((k) => {
      const s = summary[k];
      const al = cross_model_alignment[k];
      return {
        key: k,
        label: MODEL_LABELS[k],
        params: (s.n_params / 1e6).toFixed(2) + 'M',
        bpb: s.test_bpb.mean,
        bpb_std: s.test_bpb.std,
        t1: s.acc_t1.mean * 100,
        t4: s.acc_t4.mean * 100,
        grad_f1: s.grad_f1.mean,
        grad_f1_tol1: s.grad_f1_tol1.mean,
        grad_auprc: s.grad_auprc.mean,
        cosine_f1: s.cosine_f1.mean,
        router_f1: s.router_f1 ? s.router_f1.mean : null,
        r_router: al ? al.pearson_r_grad_vs_hnet_router : null,
      };
    });
    return [...rows].sort((a, b) => {
      const av = a[sortCol] ?? -1;
      const bv = b[sortCol] ?? -1;
      return sortAsc ? av - bv : bv - av;
    });
  }, [summary, cross_model_alignment, sortCol, sortAsc]);

  // Ablations rows (k=2,4,6 on soft_mtp; N=2,4,6 on hnet_soft_mtp)
  const ablationRows = useMemo(() => {
    const s42Soft = main_runs_seed42.find((r) => r.objective === 'soft_mtp');
    const s42Hnet = main_runs_seed42.find((r) => r.objective === 'hnet_soft_mtp');
    const kRuns = [...ablation_runs.filter((r) => r.objective === 'soft_mtp'), s42Soft]
      .filter(Boolean)
      .sort((a, b) => a.mtp_k - b.mtp_k);
    const nRuns = [...ablation_runs.filter((r) => r.objective === 'hnet_soft_mtp'), s42Hnet]
      .filter(Boolean)
      .sort((a, b) => a.hnet_target_n - b.hnet_target_n);
    return { kRuns, nRuns };
  }, [ablation_runs, main_runs_seed42]);

  const toggleSort = (col) => {
    if (sortCol === col) {
      setSortAsc((v) => !v);
    } else {
      setSortCol(col);
      setSortAsc(col === 'bpb');
    }
  };

  return (
    <div className="min-h-screen text-slate-100">
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#07090f]/85 backdrop-blur-md">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5 text-sm font-semibold tracking-tight">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 shadow-[0_0_10px_#22d3ee]" />
            <span>soft-mtp-concept-boundaries</span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-slate-400">
            <a href="#explorer" className="hover:text-cyan-300 transition">3D Explorer</a>
            <a href="#findings" className="hover:text-cyan-300 transition">Results</a>
            <a href="#ablations" className="hover:text-cyan-300 transition">Ablations</a>
            <a href="#figures" className="hover:text-cyan-300 transition">Figures</a>
            <a href="#method" className="hover:text-cyan-300 transition">Method</a>
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/40 text-xs font-medium flex items-center gap-1.5 transition"
            >
              <FileText className="w-3.5 h-3.5" /> Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/soft-mtp-concept-boundaries"
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-medium flex items-center gap-1.5 transition"
            >
              <Github className="w-3.5 h-3.5" /> Code
            </a>
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-10 sm:py-14 space-y-16">
        {/* Hero Header */}
        <section className="space-y-6 max-w-4xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-300 text-xs font-mono">
            <Cpu className="w-3.5 h-3.5" /> 19 Modal A10G Runs · 17M-Param Byte Transformers · 3 Seeds
          </div>
          <h1 className="font-serif text-3xl sm:text-5xl font-semibold tracking-tight text-white leading-[1.12]">
            Where Do Transformers Think a Concept Ends?
          </h1>
          <p className="text-base sm:text-lg text-slate-300 leading-relaxed">
            Soft Multi-Token Prediction&apos;s one-line free KL self-distillation trick (
            <code className="px-1.5 py-0.5 rounded bg-slate-800/90 text-cyan-300 font-mono text-sm">
              h_ntp += h_mtp.detach() - h_mtp
            </code>
            ) vs.\ H-Net-style Dynamic Byte-Chunking across structured Python code, symbolic calculus, and simulated
            physics trajectories.
          </p>
        </section>

        {/* Viral Hero 3D Interactive Centerpiece */}
        <section id="explorer" className="space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
            <div>
              <h2 className="text-lg sm:text-xl font-semibold text-white flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-cyan-400" />
                Interactive 3D Token-Horizon Ribbon &amp; Concept-Boundary Wave
              </h2>
              <p className="text-xs sm:text-sm text-slate-400">
                100% real PyTorch outputs from held-out test sequences. Drag to orbit, switch models, scrub any byte, or
                click the sequence strip to inspect live multi-step lookahead arches (<code className="text-cyan-300">t+1..t+4</code>) and H-Net router spikes.
              </p>
            </div>
          </div>
          <TokenHorizonScene visTrajectories={vis_trajectories} summary={summary} />
        </section>

        {/* Headline KPI Cards */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="glass-panel rounded-xl p-5 space-y-1.5">
            <div className="text-xs font-mono uppercase text-slate-400">Soft-MTP vs Hard-MTP Grad F1</div>
            <div className="text-3xl font-bold text-cyan-300">+4.12 pp</div>
            <div className="text-xs text-slate-300">
              0.3018 vs 0.2606 (<span className="font-mono text-cyan-200">p = {stat_tests.soft_mtp_vs_hard_mtp_grad_f1.p_value.toFixed(4)}</span>). Hard-MTP fails to sharpen gradient boundaries; Soft-MTP uniquely does.
            </div>
          </div>
          <div className="glass-panel rounded-xl p-5 space-y-1.5">
            <div className="text-xs font-mono uppercase text-slate-400">4-Byte Lookahead (t+4)</div>
            <div className="text-3xl font-bold text-emerald-300">87.49%</div>
            <div className="text-xs text-slate-300">
              +3.42 pp over NTP 84.07% (<span className="font-mono text-emerald-200">p = {stat_tests.soft_mtp_vs_ntp_acc_t4.p_value.toFixed(4)}</span>) while cutting cross-seed BPB variance 3–5×.
            </div>
          </div>
          <div className="glass-panel rounded-xl p-5 space-y-1.5">
            <div className="text-xs font-mono uppercase text-slate-400">Code AST &amp; Physics Spikes</div>
            <div className="text-3xl font-bold text-amber-300">+9.7 pp / +53%</div>
            <div className="text-xs text-slate-300">
              Soft-MTP reaches 0.409 Grad-F1 on Code AST (+9.7 pp vs Hard-MTP) and 0.210 on Physics events (+53% rel. vs NTP).
            </div>
          </div>
          <div className="glass-panel rounded-xl p-5 space-y-1.5">
            <div className="text-xs font-mono uppercase text-slate-400">H-Net + Soft-MTP Peak Rep F1</div>
            <div className="text-3xl font-bold text-pink-300">0.3588 / 0.654</div>
            <div className="text-xs text-slate-300">
              Highest Cosine-Jump F1 (0.3588) &amp; ±1-byte Grad F1 (0.6536); Soft-MTP improves H-Net by −0.0064 BPB (p=0.0154).
            </div>
          </div>
        </section>

        {/* Interactive Charts Section */}
        <section id="findings" className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
            <div>
              <h2 className="text-2xl font-serif font-semibold text-white">Interactive Benchmark Analysis</h2>
              <p className="text-sm text-slate-400">
                All curves report 3-seed means across 17.0–17.5M parameter byte-level Transformers trained on 19.7M bytes.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Chart 1: Lookahead Accuracy */}
            <div className="glass-panel rounded-2xl p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-100">Multi-Step Horizon Lookahead (t+1..t+4)</h3>
                <span className="text-xs font-mono text-cyan-300">Top-1 Acc (%) ↑</span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lookaheadData} margin={{ top: 8, right: 16, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="horizon" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[83, 93]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="NTP" stroke={MODEL_COLORS.ntp} strokeWidth={2.2} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="Hard-MTP" stroke={MODEL_COLORS.hard_mtp} strokeWidth={2.2} strokeDasharray="5 4" dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="Soft-MTP" stroke={MODEL_COLORS.soft_mtp} strokeWidth={2.6} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="H-Net+Soft-MTP" stroke={MODEL_COLORS.hnet_soft_mtp} strokeWidth={2.4} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 2: Training Dynamics with Toggle */}
            <div className="glass-panel rounded-2xl p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-100">Training-Step Dynamics (200–1200)</h3>
                <div className="flex items-center gap-1 bg-slate-900 rounded-lg p-0.5 border border-slate-800 text-xs">
                  <button
                    onClick={() => setDynMetric('grad_f1')}
                    className={`px-2.5 py-1 rounded-md transition ${
                      dynMetric === 'grad_f1' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Grad-Jump F1
                  </button>
                  <button
                    onClick={() => setDynMetric('test_bpb')}
                    className={`px-2.5 py-1 rounded-md transition ${
                      dynMetric === 'test_bpb' ? 'bg-cyan-500/20 text-cyan-200' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Test BPB
                  </button>
                </div>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={dynamicsData} margin={{ top: 8, right: 16, left: -6, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="step" stroke="#94a3b8" fontSize={12} />
                    <YAxis
                      domain={dynMetric === 'grad_f1' ? [0.25, 0.32] : [0.265, 0.45]}
                      stroke="#94a3b8"
                      fontSize={12}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {ORDER.map((k) => (
                      <Line
                        key={k}
                        type="monotone"
                        dataKey={MODEL_LABELS[k]}
                        stroke={MODEL_COLORS[k]}
                        strokeWidth={k.includes('soft') ? 2.5 : 1.8}
                        strokeDasharray={k === 'hard_mtp' || k === 'hnet_ntp' ? '4 4' : undefined}
                        dot={{ r: 3 }}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Chart 3: Per-Domain Gradient-Jump F1 */}
          <div className="glass-panel rounded-2xl p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Per-Domain Concept-Boundary Sharpening (Gradient-Jump F1 ↑)</h3>
              <span className="text-xs font-mono text-slate-400">Held-out Test Splits</span>
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={domainData} margin={{ top: 8, right: 16, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="domain" stroke="#94a3b8" fontSize={12} />
                  <YAxis domain={[0, 0.45]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 8, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="NTP" fill={MODEL_COLORS.ntp} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Hard-MTP" fill={MODEL_COLORS.hard_mtp} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Soft-MTP" fill={MODEL_COLORS.soft_mtp} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="H-Net+Soft-MTP" fill={MODEL_COLORS.hnet_soft_mtp} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Sortable Main Results Table */}
          <div className="glass-panel rounded-2xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-800/80 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white">Main 3-Seed Benchmark Table (Click column headers to sort)</h3>
              <span className="text-xs text-slate-400 font-mono">seeds = [42, 137, 2025]</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs sm:text-sm">
                <thead className="bg-slate-900/80 text-slate-300 font-mono text-xs border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3">Model</th>
                    <th className="px-3 py-3">Params</th>
                    {[
                      ['bpb', 'Test BPB ↓'],
                      ['t1', 't+1 % ↑'],
                      ['t4', 't+4 % ↑'],
                      ['grad_f1', 'Grad F1 ↑'],
                      ['grad_f1_tol1', 'Grad F1±1 ↑'],
                      ['grad_auprc', 'Grad AUPRC ↑'],
                      ['cosine_f1', 'Cosine F1 ↑'],
                      ['router_f1', 'Router F1 ↑'],
                    ].map(([col, lbl]) => (
                      <th key={col} className="px-3 py-3">
                        <button
                          onClick={() => toggleSort(col)}
                          className="inline-flex items-center gap-1 hover:text-cyan-300 transition"
                        >
                          {lbl} <ArrowUpDown className="w-3 h-3 opacity-60" />
                        </button>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono text-xs">
                  {tableRows.map((r) => (
                    <tr key={r.key} className="hover:bg-slate-800/40 transition">
                      <td className="px-4 py-3 font-sans font-semibold text-slate-100 flex items-center gap-2">
                        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: MODEL_COLORS[r.key] }} />
                        {r.label}
                      </td>
                      <td className="px-3 py-3 text-slate-400">{r.params}</td>
                      <td className="px-3 py-3 text-slate-100">
                        {r.bpb.toFixed(4)} <span className="text-slate-500">±{r.bpb_std.toFixed(4)}</span>
                      </td>
                      <td className="px-3 py-3 text-slate-200">{r.t1.toFixed(2)}%</td>
                      <td className="px-3 py-3 text-emerald-300 font-semibold">{r.t4.toFixed(2)}%</td>
                      <td className="px-3 py-3 text-cyan-300 font-semibold">{r.grad_f1.toFixed(4)}</td>
                      <td className="px-3 py-3 text-slate-200">{r.grad_f1_tol1.toFixed(4)}</td>
                      <td className="px-3 py-3 text-slate-200">{r.grad_auprc.toFixed(4)}</td>
                      <td className="px-3 py-3 text-pink-300 font-semibold">{r.cosine_f1.toFixed(4)}</td>
                      <td className="px-3 py-3 text-slate-300">{r.router_f1 != null ? r.router_f1.toFixed(4) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Ablations */}
        <section id="ablations" className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="glass-panel rounded-2xl p-5 space-y-3">
            <h3 className="text-sm font-semibold text-white">Ablation A: Soft-MTP Lookahead Horizon (k = 2, 4, 6)</h3>
            <p className="text-xs text-slate-400">
              Expanding the lookahead horizon monotonically lowers BPB and triggers a sharp jump in gradient-boundary F1 once k ≥ 4 matches the 4.6-byte average concept span.
            </p>
            <table className="w-full text-xs font-mono">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 text-left">Horizon k</th>
                  <th className="py-2 text-right">Test BPB ↓</th>
                  <th className="py-2 text-right">Grad F1 ↑</th>
                  <th className="py-2 text-right">Grad AUPRC ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {ablationRows.kRuns.map((r) => (
                  <tr key={r.mtp_k}>
                    <td className="py-2 text-cyan-300 font-semibold">k = {r.mtp_k}</td>
                    <td className="py-2 text-right">{r.final_metrics.test_bpb.toFixed(4)}</td>
                    <td className="py-2 text-right text-cyan-200">{r.final_metrics.boundary_signals.grad_jump.f1.toFixed(4)}</td>
                    <td className="py-2 text-right">{r.final_metrics.boundary_signals.grad_jump.auprc.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="glass-panel rounded-2xl p-5 space-y-3">
            <h3 className="text-sm font-semibold text-white">Ablation B: H-Net Compression Ratio (N = 2, 4, 6)</h3>
            <p className="text-xs text-slate-400">
              Stronger dynamic chunking compression trades 0.0048 BPB for a +9.3 pp surge in learned router boundary F1 (0.228 → 0.321) and +2.4 pp in gradient F1.
            </p>
            <table className="w-full text-xs font-mono">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 text-left">Target N</th>
                  <th className="py-2 text-right">Test BPB ↓</th>
                  <th className="py-2 text-right">Router F1 ↑</th>
                  <th className="py-2 text-right">Grad F1 ↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {ablationRows.nRuns.map((r) => (
                  <tr key={r.hnet_target_n}>
                    <td className="py-2 text-pink-300 font-semibold">N = {Math.round(r.hnet_target_n)}</td>
                    <td className="py-2 text-right">{r.final_metrics.test_bpb.toFixed(4)}</td>
                    <td className="py-2 text-right text-pink-200">{r.final_metrics.boundary_signals.router_p.f1.toFixed(4)}</td>
                    <td className="py-2 text-right">{r.final_metrics.boundary_signals.grad_jump.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="space-y-5">
          <div>
            <h2 className="text-2xl font-serif font-semibold text-white">Publication Figures (300 DPI)</h2>
            <p className="text-sm text-slate-400">All figures are programmatically generated from raw Modal GPU outputs in <code className="text-slate-300">results/</code>.</p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {[
              ['fig1_main_comparison.png', 'Figure 1 — Main 3-Seed Comparison: Test BPB, t+1..t+4 Lookahead, and Latent Boundary Alignment'],
              ['fig2_training_dynamics.png', 'Figure 2 — Training Dynamics: BPB Convergence and Early Emergence of Sharp Concept-Boundary Gradients'],
              ['fig3_domain_and_ablations.png', 'Figure 3 — Per-Domain Breakdown (Code, Math, Physics) and Horizon k / Compression N Ablations'],
              ['fig4_boundary_anatomy.png', 'Figure 4 — Byte-Level Concept-Boundary Anatomy on Held-Out Python Code & Physics Collision Trajectories'],
            ].map(([file, caption]) => (
              <figure key={file} className="glass-panel rounded-2xl overflow-hidden p-3 space-y-2.5">
                <img src={`/figures/${file}`} alt={caption} className="w-full rounded-xl bg-white p-1.5" loading="lazy" />
                <figcaption className="text-xs text-slate-300 px-1">{caption}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Methodology, Nuanced Findings & Paper */}
        <section id="method" className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="glass-panel rounded-2xl p-6 space-y-4">
            <h2 className="text-xl font-serif font-semibold text-white flex items-center gap-2">
              <Activity className="w-5 h-5 text-cyan-400" /> Why One Line Gives Free KL Self-Distillation
            </h2>
            <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs font-mono text-cyan-200 overflow-x-auto leading-relaxed">
{`# Exact Soft-MTP forward + backward trick:
h_ntp_eff = h_ntp + (h_mtp.detach() - h_mtp)
loss_ntp      = cross_entropy(lm_head(h_ntp_eff), y_t1)
loss_mtp_self = cross_entropy(lm_head(h_mtp),     y_t1)
loss_future   = mean(CE(head_j(h_mtp), y_tj) for j in 2..k)`}
            </pre>
            <p className="text-sm text-slate-300 leading-relaxed">
              In the forward pass, <code className="text-cyan-300">h_mtp.detach() - h_mtp = 0</code> identically. In the
              backward pass, the one-hot target <code className="text-cyan-300">y_t1</code> cancels out of{' '}
              <code className="text-cyan-300">d(loss_ntp + loss_mtp_self) / d(h_mtp) = Wᵀ(p_mtp − p_ntp)</code> — the
              exact analytical gradient of forward KL self-distillation <code className="text-cyan-300">KL(sg(p_ntp) ‖ p_mtp)</code>{' '}
              with zero extra softmax or divergence computation.
            </p>
          </div>

          <div className="glass-panel rounded-2xl p-6 space-y-4">
            <h2 className="text-xl font-serif font-semibold text-white">Key Nuances &amp; Limitations</h2>
            <ul className="space-y-3 text-sm text-slate-300 list-disc pl-5">
              <li>
                <strong className="text-white">±1-Byte Phase Offset:</strong> While ±1-byte tolerance F1 reaches{' '}
                <code className="text-pink-300">0.635–0.667</code>, exact-byte NMI remains near zero (<code className="text-slate-200">0.001–0.002</code>) because Transformers fire boundary spikes either on closing delimiters or on the first high-entropy byte inside the next concept.
              </li>
              <li>
                <strong className="text-white">Early vs. Late Boundary Complementarity:</strong> Layer-2 H-Net router probabilities correlate more strongly with raw NTP gradients (<code className="text-slate-200">r = 0.296</code>) than with final-layer Soft-MTP gradients (<code className="text-cyan-300">r = 0.126</code>), showing that dynamic chunking and lookahead self-distillation capture complementary hierarchical boundaries.
              </li>
              <li>
                <strong className="text-white">Scale &amp; Context Scope:</strong> Controlled 17M-parameter models on 256-byte structured corpora isolate exact ground-truth boundaries; scaling to 1B+ parameters and 32k-byte multi-stage H-Net hierarchies remains future work.
              </li>
            </ul>
            <div className="pt-2 flex flex-wrap gap-3">
              <a
                href="/paper.pdf"
                target="_blank"
                rel="noreferrer"
                className="px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 transition"
              >
                Read Full LaTeX Paper (PDF) <ExternalLink className="w-3.5 h-3.5" />
              </a>
              <a
                href="https://github.com/solanaminter/soft-mtp-concept-boundaries"
                target="_blank"
                rel="noreferrer"
                className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 font-medium text-xs flex items-center gap-1.5 transition"
              >
                Reproduce on Modal GPU <Github className="w-3.5 h-3.5" />
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        Soft-MTP Concept Boundaries · Built with PyTorch, Modal A10G, Three.js, React &amp; LaTeX · 100% Real Executed Data
      </footer>
    </div>
  );
}
