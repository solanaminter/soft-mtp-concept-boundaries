import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { Play, Pause, RotateCcw, Sparkles, Layers } from 'lucide-react';

const MODEL_META = {
  ntp: { label: 'NTP', color: '#94a3b8', hex: 0x94a3b8, desc: 'Pure next-token prediction baseline' },
  hard_mtp: { label: 'Hard-MTP (k=4)', color: '#f59e0b', hex: 0xf59e0b, desc: 'Standard multi-token heads without self-distillation' },
  soft_mtp: { label: 'Soft-MTP (k=4)', color: '#22d3ee', hex: 0x22d3ee, desc: 'One-line free KL self-distillation (h_ntp += h_mtp.detach() - h_mtp)' },
  hnet_soft_mtp: { label: 'H-Net + Soft-MTP', color: '#f472b6', hex: 0xf472b6, desc: 'Dynamic byte-chunking router + Soft-MTP' },
};

const DOMAIN_META = {
  code: { label: 'Python Code (AST)', badge: 'AST Tokens' },
  math: { label: 'Symbolic Math', badge: 'Expr Tree' },
  physics: { label: 'Physics Collision', badge: 'Events' },
};

const VISIBLE_LEN = 64;
const STEP_X = 0.68;

function makeCharTexture(ch, isGtBoundary, isCursor) {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = isCursor ? 'rgba(34, 211, 238, 0.28)' : isGtBoundary ? 'rgba(250, 204, 21, 0.14)' : 'rgba(15, 23, 42, 0.85)';
  ctx.fillRect(0, 0, 128, 128);

  ctx.strokeStyle = isCursor ? '#22d3ee' : isGtBoundary ? '#facc15' : 'rgba(148, 163, 184, 0.25)';
  ctx.lineWidth = isCursor ? 8 : 4;
  ctx.strokeRect(4, 4, 120, 120);

  const display = ch === '\n' ? '↵' : ch === ' ' ? '·' : ch;
  ctx.fillStyle = isCursor ? '#ecfeff' : isGtBoundary ? '#fef08a' : '#e2e8f0';
  ctx.font = 'bold 68px JetBrains Mono, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(display, 64, 68);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

export default function TokenHorizonScene({ visTrajectories, summary }) {
  const [modelKey, setModelKey] = useState('hnet_soft_mtp');
  const [domainKey, setDomainKey] = useState('code');
  const [cursor, setCursor] = useState(14);
  const [playing, setPlaying] = useState(true);
  const [showArches, setShowArches] = useState(true);
  const [showWave, setShowWave] = useState(true);
  const [showSpikes, setShowSpikes] = useState(true);
  const [showGt, setShowGt] = useState(true);
  const [autoOrbit, setAutoOrbit] = useState(false);

  const mountRef = useRef(null);
  const stateRef = useRef({
    modelKey,
    domainKey,
    cursor,
    showArches,
    showWave,
    showSpikes,
    showGt,
    autoOrbit,
  });

  useEffect(() => {
    stateRef.current = { modelKey, domainKey, cursor, showArches, showWave, showSpikes, showGt, autoOrbit };
  }, [modelKey, domainKey, cursor, showArches, showWave, showSpikes, showGt, autoOrbit]);

  // Auto-advance cursor when playing
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setCursor((c) => (c + 1) % (VISIBLE_LEN - 5));
    }, 620);
    return () => clearInterval(id);
  }, [playing]);

  const activeTraj = useMemo(() => {
    return visTrajectories?.[modelKey]?.[domainKey] || null;
  }, [visTrajectories, modelKey, domainKey]);

  const hnetTraj = useMemo(() => {
    return visTrajectories?.hnet_soft_mtp?.[domainKey] || null;
  }, [visTrajectories, domainKey]);

  // Normalized grad_jump for crisp 3D wave amplitude
  const normGradWave = useMemo(() => {
    if (!activeTraj) return [];
    const arr = activeTraj.grad_jump.slice(0, VISIBLE_LEN);
    const body = arr.slice(1);
    const min = Math.min(...body);
    const max = Math.max(...body);
    const span = Math.max(1e-4, max - min);
    return arr.map((v, i) => (i === 0 ? 0.65 : Math.max(0.05, Math.min(1.0, (v - min) / span))));
  }, [activeTraj]);

  // Three.js scene lifecycle
  const sceneObjectsRef = useRef(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 960;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x060913, 0.018);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200);
    camera.position.set(0, 10.5, 22.5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI * 0.48;
    controls.minDistance = 8;
    controls.maxDistance = 42;
    controls.target.set(0, 1.8, 0);

    // Lighting
    const ambient = new THREE.AmbientLight(0x94a3b8, 0.85);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0x38bdf8, 1.6);
    keyLight.position.set(12, 20, 14);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xf472b6, 1.2);
    rimLight.position.set(-15, 12, -10);
    scene.add(rimLight);

    // Subtle scientific grid floor
    const grid = new THREE.GridHelper(64, 48, 0x1e293b, 0x0f172a);
    grid.position.y = -0.35;
    scene.add(grid);

    // Dynamic groups
    const tilesGroup = new THREE.Group();
    const waveGroup = new THREE.Group();
    const spikesGroup = new THREE.Group();
    const gtGroup = new THREE.Group();
    const archesGroup = new THREE.Group();
    scene.add(tilesGroup, waveGroup, spikesGroup, gtGroup, archesGroup);

    // Ambient floating particles
    const partGeo = new THREE.BufferGeometry();
    const partCount = 220;
    const partPos = new Float32Array(partCount * 3);
    for (let i = 0; i < partCount; i++) {
      partPos[i * 3] = (Math.random() - 0.5) * 52;
      partPos[i * 3 + 1] = Math.random() * 14 + 0.5;
      partPos[i * 3 + 2] = (Math.random() - 0.5) * 28;
    }
    partGeo.setAttribute('position', new THREE.BufferAttribute(partPos, 3));
    const partMat = new THREE.PointsMaterial({ color: 0x38bdf8, size: 0.09, transparent: true, opacity: 0.35 });
    const particles = new THREE.Points(partGeo, partMat);
    scene.add(particles);

    sceneObjectsRef.current = {
      scene,
      camera,
      renderer,
      controls,
      tilesGroup,
      waveGroup,
      spikesGroup,
      gtGroup,
      archesGroup,
    };

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      particles.rotation.y = t * 0.02;

      if (stateRef.current.autoOrbit) {
        controls.autoRotate = true;
        controls.autoRotateSpeed = 0.8;
      } else {
        controls.autoRotate = false;
      }

      // Subtle pulse on lookahead arches
      archesGroup.children.forEach((child, idx) => {
        if (child.material && child.material.emissiveIntensity !== undefined) {
          child.material.emissiveIntensity = 0.75 + 0.25 * Math.sin(t * 4.0 - idx * 0.8);
        }
      });

      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 960;
      const h = container.clientHeight || 480;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Rebuild 3D geometry whenever model, domain, cursor, or toggles change
  useEffect(() => {
    const objs = sceneObjectsRef.current;
    if (!objs || !activeTraj) return;

    const { tilesGroup, waveGroup, spikesGroup, gtGroup, archesGroup } = objs;
    const clearGroup = (g) => {
      while (g.children.length > 0) {
        const c = g.children[0];
        if (c.geometry) c.geometry.dispose();
        if (c.material) {
          if (c.material.map) c.material.map.dispose();
          c.material.dispose();
        }
        g.remove(c);
      }
    };
    clearGroup(tilesGroup);
    clearGroup(waveGroup);
    clearGroup(spikesGroup);
    clearGroup(gtGroup);
    clearGroup(archesGroup);

    const text = activeTraj.text.slice(0, VISIBLE_LEN);
    const gt = activeTraj.gt_boundaries.slice(0, VISIBLE_LEN);
    const bpb = activeTraj.bpb.slice(0, VISIBLE_LEN);
    const routerP = activeTraj.router_p
      ? activeTraj.router_p.slice(0, VISIBLE_LEN)
      : hnetTraj?.router_p?.slice(0, VISIBLE_LEN) || [];
    const halfSpan = ((VISIBLE_LEN - 1) * STEP_X) / 2;
    const xAt = (i) => i * STEP_X - halfSpan;
    const zAt = (i) => Math.sin(i * 0.14) * 1.15;

    const modelHex = MODEL_META[modelKey].hex;

    // 1. Byte Sequence Ribbon Tiles
    const tileGeo = new THREE.BoxGeometry(0.56, 0.16, 0.56);
    for (let i = 0; i < VISIBLE_LEN; i++) {
      const ch = text[i] || ' ';
      const isCursor = i === cursor;
      const isGt = gt[i] === 1;
      const tex = makeCharTexture(ch, isGt, isCursor);
      const mat = new THREE.MeshStandardMaterial({
        map: tex,
        roughness: 0.35,
        metalness: 0.25,
        emissive: isCursor ? new THREE.Color(0x06b6d4) : new THREE.Color(0x000000),
        emissiveIntensity: isCursor ? 0.55 : 0.0,
      });
      const mesh = new THREE.Mesh(tileGeo.clone(), mat);
      const lift = isCursor ? 0.22 : Math.min(0.45, bpb[i] * 0.14);
      mesh.position.set(xAt(i), lift, zAt(i));
      tilesGroup.add(mesh);

      // Ground-truth concept boundary beacons along front rail
      if (showGt && isGt) {
        const beaconGeo = new THREE.OctahedronGeometry(0.14, 0);
        const beaconMat = new THREE.MeshStandardMaterial({
          color: 0xfacc15,
          emissive: 0xfacc15,
          emissiveIntensity: 0.75,
        });
        const beacon = new THREE.Mesh(beaconGeo, beaconMat);
        beacon.position.set(xAt(i), 0.12, zAt(i) + 0.65);
        gtGroup.add(beacon);
      }
    }
    tileGeo.dispose();

    // 2. Latent Concept-Boundary Gradient Wave Ribbon (3D continuous surface)
    if (showWave && normGradWave.length === VISIBLE_LEN) {
      const positions = [];
      const colors = [];
      const indices = [];
      const cLow = new THREE.Color(0x0f172a);
      const cHigh = new THREE.Color(modelHex);

      for (let i = 0; i < VISIBLE_LEN; i++) {
        const x = xAt(i);
        const z = zAt(i) - 1.45;
        const h = 0.25 + normGradWave[i] * 4.2;

        // Bottom vertex
        positions.push(x, 0.0, z);
        colors.push(cLow.r, cLow.g, cLow.b);
        // Top vertex
        positions.push(x, h, z);
        const cMix = cLow.clone().lerp(cHigh, 0.3 + 0.7 * normGradWave[i]);
        colors.push(cMix.r, cMix.g, cMix.b);

        if (i < VISIBLE_LEN - 1) {
          const a = i * 2;
          const b = a + 1;
          const c = a + 2;
          const d = a + 3;
          indices.push(a, c, b, b, c, d);
        }
      }

      const waveGeo = new THREE.BufferGeometry();
      waveGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      waveGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      waveGeo.setIndex(indices);
      waveGeo.computeVertexNormals();

      const waveMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.72,
        roughness: 0.25,
        metalness: 0.15,
      });
      waveGroup.add(new THREE.Mesh(waveGeo, waveMat));

      // Glowing crest line along the top of the gradient wave
      const crestPts = normGradWave.map((v, i) => new THREE.Vector3(xAt(i), 0.28 + v * 4.2, zAt(i) - 1.45));
      const crestCurve = new THREE.CatmullRomCurve3(crestPts);
      const crestGeo = new THREE.TubeGeometry(crestCurve, VISIBLE_LEN * 3, 0.055, 8, false);
      const crestMat = new THREE.MeshStandardMaterial({
        color: modelHex,
        emissive: modelHex,
        emissiveIntensity: 0.9,
      });
      waveGroup.add(new THREE.Mesh(crestGeo, crestMat));
    }

    // 3. H-Net Dynamic Chunking Boundary Spikes
    if (showSpikes && routerP.length === VISIBLE_LEN) {
      const isActiveHnet = modelKey === 'hnet_soft_mtp';
      for (let i = 1; i < VISIBLE_LEN; i++) {
        const p = routerP[i];
        if (p < 0.28) continue;
        const h = p * 4.4;
        const spikeGeo = new THREE.CylinderGeometry(0.03, 0.11, h, 6);
        const spikeMat = new THREE.MeshStandardMaterial({
          color: 0xf472b6,
          emissive: 0xec4899,
          emissiveIntensity: p >= 0.5 ? (isActiveHnet ? 0.95 : 0.45) : 0.2,
          transparent: true,
          opacity: isActiveHnet ? 0.88 : 0.32,
        });
        const spike = new THREE.Mesh(spikeGeo, spikeMat);
        spike.position.set(xAt(i), h / 2, zAt(i) - 0.55);
        spikesGroup.add(spike);
      }
    }

    // 4. Multi-Step Lookahead Arches (t+1..t+4) from cursor byte
    if (showArches && activeTraj.lookahead_conf?.[cursor]) {
      const confs = activeTraj.lookahead_conf[cursor];
      const hits = activeTraj.lookahead_hit[cursor];
      const archColors = [0x38bdf8, 0x22d3ee, 0xa855f7, 0xf472b6];

      for (let hIdx = 0; hIdx < 4; hIdx++) {
        const targetIdx = cursor + hIdx + 1;
        if (targetIdx >= VISIBLE_LEN) continue;
        const conf = confs[hIdx] ?? 0;
        const hit = hits[hIdx] === 1;

        const p0 = new THREE.Vector3(xAt(cursor), 0.35, zAt(cursor));
        const p2 = new THREE.Vector3(xAt(targetIdx), 0.35, zAt(targetIdx));
        const midX = (p0.x + p2.x) / 2;
        const midZ = (p0.z + p2.z) / 2;
        const archHeight = 1.5 + hIdx * 1.05 + conf * 1.4;
        const p1 = new THREE.Vector3(midX, archHeight, midZ);

        const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);
        const radius = 0.035 + conf * 0.085;
        const tubeGeo = new THREE.TubeGeometry(curve, 28, radius, 10, false);
        const col = hit ? archColors[hIdx] : 0xf59e0b;
        const tubeMat = new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: hit ? 0.85 : 0.35,
          transparent: true,
          opacity: Math.max(0.32, 0.35 + conf * 0.65),
          roughness: 0.2,
        });
        archesGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

        // Landing ring at target byte
        const ringGeo = new THREE.TorusGeometry(0.24, 0.035, 8, 24);
        const ringMat = new THREE.MeshStandardMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: 0.9,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.set(p2.x, 0.32, p2.z);
        archesGroup.add(ring);
      }
    }
  }, [activeTraj, hnetTraj, modelKey, domainKey, cursor, normGradWave, showArches, showWave, showSpikes, showGt]);

  const handleResetCamera = () => {
    if (!sceneObjectsRef.current) return;
    const { camera, controls } = sceneObjectsRef.current;
    camera.position.set(0, 10.5, 22.5);
    controls.target.set(0, 1.8, 0);
    controls.update();
  };

  if (!activeTraj) return null;

  const curChar = activeTraj.text[cursor] === '\n' ? '↵' : activeTraj.text[cursor] === ' ' ? '␣' : activeTraj.text[cursor];
  const curConfs = activeTraj.lookahead_conf[cursor] || [0, 0, 0, 0];
  const curHits = activeTraj.lookahead_hit[cursor] || [0, 0, 0, 0];
  const curRouter = activeTraj.router_p ? activeTraj.router_p[cursor] : hnetTraj?.router_p?.[cursor];
  const modelSummary = summary?.[modelKey];

  return (
    <div className="glass-panel rounded-2xl overflow-hidden shadow-2xl shadow-cyan-950/30">
      {/* Top Control Bar */}
      <div className="p-4 sm:p-5 border-b border-slate-800/80 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          {Object.entries(MODEL_META).map(([key, meta]) => {
            const active = modelKey === key;
            return (
              <button
                key={key}
                onClick={() => setModelKey(key)}
                className={`px-3.5 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-all flex items-center gap-2 border ${
                  active
                    ? 'bg-slate-800/95 text-white border-cyan-400/70 shadow-lg shadow-cyan-500/15'
                    : 'bg-slate-900/60 text-slate-400 border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: meta.color }} />
                {meta.label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {Object.entries(DOMAIN_META).map(([key, meta]) => {
            const active = domainKey === key;
            return (
              <button
                key={key}
                onClick={() => {
                  setDomainKey(key);
                  setCursor(10);
                }}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all border ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-200 border-cyan-400/50'
                    : 'bg-slate-900/50 text-slate-400 border-slate-800 hover:text-slate-200'
                }`}
              >
                {meta.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 3D WebGL Viewport */}
      <div className="relative h-[430px] sm:h-[490px] w-full bg-[#050811]">
        <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Floating Live Telemetry Card */}
        <div className="pointer-events-none absolute top-4 left-4 bg-slate-950/80 border border-slate-800/90 backdrop-blur-md rounded-xl p-3.5 max-w-[270px] text-xs space-y-2">
          <div className="flex items-center justify-between gap-3">
            <span className="font-mono text-slate-400">BYTE #{cursor}</span>
            <span className="px-2 py-0.5 rounded bg-cyan-500/15 text-cyan-300 font-mono font-semibold">
              &apos;{curChar}&apos;
            </span>
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
            <span className="text-slate-400">Local BPB:</span>
            <span className="font-mono text-slate-100 text-right">{activeTraj.bpb[cursor].toFixed(3)} bits</span>
            <span className="text-slate-400">Grad-Jump:</span>
            <span className="font-mono text-cyan-300 text-right">{activeTraj.grad_jump[cursor].toFixed(3)}</span>
            <span className="text-slate-400">H-Net Router p:</span>
            <span className="font-mono text-pink-300 text-right">{curRouter != null ? curRouter.toFixed(3) : '—'}</span>
            <span className="text-slate-400">GT Boundary:</span>
            <span className={`font-mono text-right ${activeTraj.gt_boundaries[cursor] ? 'text-yellow-300 font-semibold' : 'text-slate-500'}`}>
              {activeTraj.gt_boundaries[cursor] ? 'YES (Start)' : 'Inside'}
            </span>
          </div>
          <div className="pt-1.5 border-t border-slate-800/80">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 mb-1">Lookahead Arches (p_true)</div>
            <div className="grid grid-cols-4 gap-1">
              {[0, 1, 2, 3].map((h) => (
                <div
                  key={h}
                  className={`rounded px-1.5 py-1 text-center font-mono text-[10px] border ${
                    curHits[h]
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                      : 'bg-amber-500/10 border-amber-500/30 text-amber-300'
                  }`}
                >
                  <div>t+{h + 1}</div>
                  <div className="font-semibold">{Math.round((curConfs[h] || 0) * 100)}%</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Floating Model Summary Pill */}
        {modelSummary && (
          <div className="pointer-events-none hidden sm:block absolute top-4 right-4 bg-slate-950/80 border border-slate-800/90 backdrop-blur-md rounded-xl p-3.5 text-xs space-y-1">
            <div className="flex items-center gap-2 font-semibold text-slate-100">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              {MODEL_META[modelKey].label} (3-Seed Mean)
            </div>
            <div className="text-[11px] text-slate-400 max-w-[230px]">{MODEL_META[modelKey].desc}</div>
            <div className="pt-1.5 flex items-center gap-3 font-mono text-[11px]">
              <span className="text-slate-300">BPB <b className="text-white">{modelSummary.test_bpb.mean.toFixed(4)}</b></span>
              <span className="text-slate-300">t+4 <b className="text-cyan-300">{(modelSummary.acc_t4.mean * 100).toFixed(1)}%</b></span>
              <span className="text-slate-300">gF1 <b className="text-pink-300">{modelSummary.grad_f1.mean.toFixed(3)}</b></span>
            </div>
          </div>
        )}

        {/* Bottom-right Legend */}
        <div className="pointer-events-none absolute bottom-3 right-4 bg-slate-950/75 border border-slate-800/80 rounded-lg px-3 py-1.5 text-[11px] text-slate-300 flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-sm bg-cyan-400" /> Grad-Jump Wave</span>
          <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-sm bg-pink-400" /> H-Net Router Spikes</span>
          <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-full bg-yellow-400" /> GT Concept Start</span>
        </div>
      </div>

      {/* Bottom Scrubber & Layer Controls */}
      <div className="p-4 bg-slate-950/70 border-t border-slate-800/80 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-center gap-3 flex-1">
          <button
            onClick={() => setPlaying((p) => !p)}
            className="p-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/40 transition"
            title={playing ? 'Pause cursor' : 'Play cursor'}
          >
            {playing ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>
          <div className="flex-1 flex items-center gap-3">
            <span className="text-xs font-mono text-slate-400 whitespace-nowrap">Cursor t={cursor}</span>
            <input
              type="range"
              min={0}
              max={VISIBLE_LEN - 5}
              value={cursor}
              onChange={(e) => {
                setPlaying(false);
                setCursor(Number(e.target.value));
              }}
              className="w-full accent-cyan-400 cursor-pointer"
            />
          </div>
          <button
            onClick={handleResetCamera}
            className="px-2.5 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1.5 border border-slate-700"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset View
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <Layers className="w-3.5 h-3.5 text-slate-400 mr-1" />
          {[
            ['Arches', showArches, setShowArches],
            ['Grad Wave', showWave, setShowWave],
            ['H-Net Spikes', showSpikes, setShowSpikes],
            ['GT Beacons', showGt, setShowGt],
            ['Auto-Orbit', autoOrbit, setAutoOrbit],
          ].map(([lbl, val, setter]) => (
            <button
              key={lbl}
              onClick={() => setter((v) => !v)}
              className={`px-2.5 py-1 rounded-md border transition ${
                val
                  ? 'bg-slate-800 text-cyan-200 border-cyan-500/40'
                  : 'bg-slate-900/40 text-slate-500 border-slate-800 hover:text-slate-300'
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive Clickable Byte Strip */}
      <div className="px-4 py-2.5 bg-slate-950/90 border-t border-slate-800/60 overflow-x-auto">
        <div className="flex items-center gap-0.5 font-mono text-xs min-w-max">
          {activeTraj.text
            .slice(0, VISIBLE_LEN)
            .split('')
            .map((ch, idx) => {
              const isGt = activeTraj.gt_boundaries[idx] === 1;
              const isCur = idx === cursor;
              const isTarget = idx > cursor && idx <= cursor + 4;
              return (
                <button
                  key={idx}
                  onClick={() => {
                    setPlaying(false);
                    setCursor(idx);
                  }}
                  className={`w-5 h-6 rounded text-center transition ${
                    isCur
                      ? 'bg-cyan-500 text-slate-950 font-bold'
                      : isTarget
                      ? 'bg-purple-500/30 text-purple-200 border border-purple-400/50'
                      : isGt
                      ? 'bg-yellow-400/15 text-yellow-200 border-b-2 border-yellow-400'
                      : 'text-slate-400 hover:bg-slate-800 hover:text-white'
                  }`}
                  title={`Byte #${idx}: '${ch}' | BPB=${activeTraj.bpb[idx].toFixed(2)} | grad_jump=${activeTraj.grad_jump[idx].toFixed(2)}`}
                >
                  {ch === '\n' ? '↵' : ch === ' ' ? '·' : ch}
                </button>
              );
            })}
        </div>
      </div>
    </div>
  );
}
