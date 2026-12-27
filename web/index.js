import init, {
    create_turntable_3d_session,
    init_panic_hook
} from './pkg/burn_nerf_guided_splats.js?v=18';
import {
    UI_COPY,
    applyStaticTranslations,
    detectInitialLang,
    persistLang
} from './i18n.js?v=18';

let currentLang = detectInitialLang();
function tCopy() {
    return UI_COPY[currentLang === 'zh-TW' ? 'zh-TW' : 'en'];
}

const W = 44, H = 44, NW = 28, NH = 28, OV = 176, WARMUP = 42, TARGET_STEPS = 160;

// 3 Contrasting 3D Topologies inside [0, 1]^3
const SCENES = {
    saturn: {
        label: 'Saturn',
        caption: '11-part 3D Saturn + tilted ring + 2 moons with occlusion.',
        spheres: (() => {
            const s = [[0.50, 0.50, 0.50, 0.095, [250, 199, 51]]];
            for (let k = 0; k < 8; k++) {
                const a = (k * Math.PI * 2) / 8;
                const col = k % 2 === 0 ? [46, 219, 250] : [250, 112, 66];
                s.push([0.50 + 0.27 * Math.cos(a), 0.50 + 0.12 * Math.sin(a), 0.50 + 0.27 * Math.sin(a), 0.056, col]);
            }
            s.push([0.22, 0.23, 0.70, 0.062, [61, 240, 143]]);
            s.push([0.78, 0.77, 0.30, 0.062, [209, 117, 250]]);
            return s;
        })()
    },
    helix: {
        label: 'DNA Helix',
        caption: '14-node intertwined double 3D spiral with continuous depth crossing.',
        spheres: (() => {
            const s = [];
            for (let k = 0; k < 7; k++) {
                const t = k / 6.0;
                const y = 0.18 + 0.64 * t;
                const ang = t * 3.8;
                s.push([0.50 + 0.23 * Math.cos(ang), y, 0.50 + 0.23 * Math.sin(ang), 0.058, [242, 87, 46]]);
                const angB = ang + Math.PI;
                s.push([0.50 + 0.23 * Math.cos(angB), y, 0.50 + 0.23 * Math.sin(angB), 0.058, [46, 209, 245]]);
            }
            return s;
        })()
    },
    cage: {
        label: 'Hollow Cage',
        caption: '14-node outer 3D frame surrounding a 100% empty interior.',
        spheres: (() => {
            const s = [];
            for (const x of [0.27, 0.73]) {
                for (const y of [0.27, 0.73]) {
                    for (const z of [0.27, 0.73]) {
                        s.push([x, y, z, 0.058, [250, 199, 56]]);
                    }
                }
            }
            for (const [x, y, z] of [
                [0.50, 0.23, 0.50], [0.50, 0.77, 0.50],
                [0.23, 0.50, 0.50], [0.77, 0.50, 0.50],
                [0.50, 0.50, 0.23], [0.50, 0.50, 0.77]
            ]) {
                s.push([x, y, z, 0.054, [41, 219, 199]]);
            }
            return s;
        })()
    }
};

const ALL_POSES = [
    [-0.75, 0.26], [0.75, -0.22], [2.20, 0.26], [-2.20, -0.22],
    [0.00, 0.32], [1.57, -0.28], [3.14, 0.20], [-1.57, -0.24]
];

let session = null;
let wasmReady = false;
let isRacing = false;
let loopBusy = false;
let seeded = false;
let step = 0;
let maxSteps = TARGET_STEPS;
let runEpoch = 0;
let sceneKey = 'saturn';
let numViews = 4;
let numSplats = 24;
let yaw = 0.55;
let pitch = 0.26;
let showEllipses = true;
let userAdjustingCamera = false;

const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
const forceReducedMotion = new URLSearchParams(window.location.search).get('reducedMotion') === '1';
function syncReducedMotionClass() {
    const active = forceReducedMotion || reducedMotionQuery.matches;
    document.documentElement.classList.toggle('is-reduced-motion', active);
    return active;
}
syncReducedMotionClass();
reducedMotionQuery.addEventListener?.('change', syncReducedMotionClass);

const backendPill = document.getElementById('backend-pill');
const stepPill = document.getElementById('step-pill');
const btnRace = document.getElementById('btn-race');
const btnReset = document.getElementById('btn-reset');
const yawSlider = document.getElementById('yaw-slider');
const pitchSlider = document.getElementById('pitch-slider');
const chkEllipses = document.getElementById('chk-ellipses');
const logsBox = document.getElementById('systemLogsBox');
const tabModeLab = document.getElementById('tab-mode-lab');
const tabModeReport = document.getElementById('tab-mode-report');
const viewLab = document.getElementById('view-lab');
const viewReport = document.getElementById('view-report');
let activeMode = 'lab';

function setActiveMode(nextMode, { updateUrl = true, scrollTarget = null, focusTab = false } = {}) {
    const mode = nextMode === 'report' ? 'report' : 'lab';
    const isReport = mode === 'report';
    activeMode = mode;

    if (isReport && isRacing) {
        isRacing = false;
        if (btnRace) {
            btnRace.textContent = step >= maxSteps ? '▶ +80 More Steps' : (step > 0 ? '▶ Resume 3D Race' : '▶ Start Fair 3D Race');
            btnRace.classList.remove('running');
        }
        logLine('Paused live 3D race while reading Technical Report.');
    }

    document.documentElement.classList.toggle('mode-report', isReport);
    if (viewLab) viewLab.hidden = isReport;
    if (viewReport) viewReport.hidden = !isReport;

    if (tabModeLab && tabModeReport) {
        tabModeLab.classList.toggle('active', !isReport);
        tabModeLab.setAttribute('aria-selected', String(!isReport));
        tabModeLab.tabIndex = isReport ? -1 : 0;

        tabModeReport.classList.toggle('active', isReport);
        tabModeReport.setAttribute('aria-selected', String(isReport));
        tabModeReport.tabIndex = isReport ? 0 : -1;

        if (focusTab) {
            (isReport ? tabModeReport : tabModeLab).focus();
        }
    }

    if (updateUrl) {
        const url = new URL(window.location.href);
        if (isReport) {
            url.searchParams.delete('view');
            url.hash = 'report';
        } else {
            url.searchParams.delete('view');
            url.hash = scrollTarget === 'architecture' ? 'architecture' : '';
        }
        const nextHref = `${url.pathname}${url.search}${url.hash}`;
        window.history.replaceState(null, '', nextHref);
    }

    if (!isReport && scrollTarget === 'architecture') {
        const archEl = document.getElementById('architecture');
        if (archEl) {
            requestAnimationFrame(() => {
                archEl.scrollIntoView({ behavior: syncReducedMotionClass() ? 'auto' : 'smooth', block: 'start' });
            });
        }
    }
}

let activeBeat = 1;
let walkthroughPaused = syncReducedMotionClass();

function updateWalkthroughSceneUi(key) {
    const meta = tCopy().wtSceneMeta[key] || tCopy().wtSceneMeta.saturn;
    document.querySelectorAll('.wt-scene-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.wtScene === key);
    });
    for (const k of ['saturn', 'helix', 'cage']) {
        const g = document.getElementById(`wt-geom-${k}`);
        if (g) g.toggleAttribute('hidden', k !== key);
    }
    const blindDbEl = document.getElementById('wt-blind-db');
    const guidedDbEl = document.getElementById('wt-guided-db');
    const blindNoteEl = document.getElementById('wt-blind-note');
    const guidedNoteEl = document.getElementById('wt-guided-note');
    const summaryEl = document.getElementById('wt-scene-summary');
    if (blindDbEl) blindDbEl.textContent = meta.blindDb;
    if (guidedDbEl) guidedDbEl.textContent = meta.guidedDb;
    if (blindNoteEl) blindNoteEl.textContent = meta.blindNote;
    if (guidedNoteEl) guidedNoteEl.textContent = meta.guidedNote;
    if (summaryEl) summaryEl.innerHTML = meta.summaryHtml;
}

function setWalkthroughBeat(nextBeat, { focusTab = false } = {}) {
    const beat = Math.min(4, Math.max(1, parseInt(nextBeat, 10) || 1));
    activeBeat = beat;
    for (let i = 1; i <= 4; i++) {
        const tab = document.getElementById(`wt-tab-${i}`);
        const panel = document.getElementById(`wt-panel-${i}`);
        const isCurrent = i === beat;
        if (tab) {
            tab.classList.toggle('active', isCurrent);
            tab.setAttribute('aria-selected', String(isCurrent));
            tab.tabIndex = isCurrent ? 0 : -1;
            if (isCurrent && focusTab) tab.focus();
        }
        if (panel) panel.hidden = !isCurrent;
    }
}

function setWalkthroughMotionPaused(paused) {
    walkthroughPaused = Boolean(paused);
    const card = document.getElementById('walkthrough-card');
    const btn = document.getElementById('btn-walkthrough-motion');
    if (card) card.classList.toggle('is-motion-paused', walkthroughPaused);
    if (btn) {
        btn.setAttribute('aria-pressed', String(walkthroughPaused));
        btn.textContent = walkthroughPaused ? tCopy().motionPlay : tCopy().motionPause;
    }
}

function syncDynamicCopy() {
    const c = tCopy();
    if (btnReset) btnReset.textContent = c.btnReset;
    if (btnRace) {
        if (!wasmReady) {
            btnRace.textContent = c.btnLoading;
        } else if (isRacing) {
            btnRace.textContent = c.btnPause;
        } else if (step >= maxSteps) {
            btnRace.textContent = c.btnMore;
        } else if (step > 0) {
            btnRace.textContent = c.btnResume;
        } else {
            btnRace.textContent = c.btnStart;
        }
    }
    if (backendPill) {
        if (wasmReady) backendPill.textContent = c.backendReady;
        else if (backendPill.textContent.includes('FAIL') || backendPill.textContent.includes('失敗')) backendPill.textContent = c.backendFailed;
        else backendPill.textContent = c.backendLoading;
    }
    const capEl = document.getElementById('caption-gt');
    if (capEl) capEl.textContent = c.sceneCaptions[sceneKey] || SCENES[sceneKey].caption;
    const scoreGuidedEl = document.getElementById('score-guided');
    if (scoreGuidedEl && !seeded) scoreGuidedEl.textContent = c.scoreWait;
    const statusNerfEl = document.getElementById('status-nerf');
    if (statusNerfEl && seeded) statusNerfEl.textContent = c.nerfSeeded;
    setWalkthroughMotionPaused(walkthroughPaused);
    updateWalkthroughSceneUi(sceneKey);
}

function applyLang(nextLang, { persist = true } = {}) {
    currentLang = nextLang === 'zh-TW' ? 'zh-TW' : 'en';
    if (persist) persistLang(currentLang);
    applyStaticTranslations(currentLang);
    syncDynamicCopy();
}

function syncModeFromLocation() {
    const hash = (window.location.hash || '').toLowerCase();
    const params = new URLSearchParams(window.location.search);
    const viewParam = (params.get('view') || '').toLowerCase();

    if (hash === '#architecture') {
        setActiveMode('lab', { updateUrl: false, scrollTarget: 'architecture' });
    } else if (hash === '#report' || hash.startsWith('#report-') || viewParam === 'report') {
        setActiveMode('report', { updateUrl: false });
    } else {
        setActiveMode('lab', { updateUrl: false });
    }
}

function logLine(msg) {
    if (!logsBox) return;
    const ts = new Date().toLocaleTimeString([], { hour12: false });
    logsBox.textContent += `\n[${ts}] ${msg}`;
    logsBox.scrollTop = logsBox.scrollHeight;
}

function project3d(x, y, z, yw, pt) {
    const cy = Math.cos(yw), sy = Math.sin(yw), cp = Math.cos(pt), sp = Math.sin(pt);
    const x0 = x - 0.5, y0 = y - 0.5, z0 = z - 0.5;
    const x1 = x0 * cy - z0 * sy, z1 = x0 * sy + z0 * cy;
    return [x1 + 0.5, y0 * cp - z1 * sp + 0.5, y0 * sp + z1 * cp + 0.5];
}

function renderTrue3dFrame(w, h, yw, pt) {
    const out = new Uint8Array(w * h * 3);
    const spheres = SCENES[sceneKey].spheres;
    const sorted = spheres.map(s => {
        const [u, v, d] = project3d(s[0], s[1], s[2], yw, pt);
        return { u, v, d, r: s[3], c: s[4] };
    }).sort((a, b) => a.d - b.d);
    const aa = 0.85 / w;

    for (let r = 0; r < h; r++) {
        const py = (r + 0.5) / h;
        for (let c = 0; c < w; c++) {
            const px = (c + 0.5) / w, idx = (r * w + c) * 3;
            let T = 1.0, ar = 0, ag = 0, ab = 0;
            for (const s of sorted) {
                const dist = Math.hypot(px - s.u, py - s.v);
                if (dist >= s.r + aa) continue;
                const cov = Math.min(1, Math.max(0, (s.r + aa - dist) / (2 * aa)));
                const shade = 0.72 + 0.28 * Math.sqrt(Math.max(0, 1 - Math.min(1, (dist / s.r) ** 2)));
                const wt = T * cov;
                ar += wt * s.c[0] * shade; ag += wt * s.c[1] * shade; ab += wt * s.c[2] * shade;
                T *= (1 - cov);
                if (T < 0.01) break;
            }
            out[idx] = Math.round(ar); out[idx + 1] = Math.round(ag); out[idx + 2] = Math.round(ab);
        }
    }
    return out;
}

function paintRgb(id, w, h, rgb) {
    if (!rgb || rgb.length < w * h * 3) return;
    const cv = document.getElementById(id), ctx = cv.getContext('2d');
    const img = ctx.createImageData(w, h);
    for (let i = 0, j = 0; i < img.data.length; i += 4, j += 3) {
        img.data[i] = rgb[j];
        img.data[i + 1] = rgb[j + 1];
        img.data[i + 2] = rgb[j + 2];
        img.data[i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
}

function computePsnrFromU8(predU8, gtU8) {
    let sq = 0;
    for (let i = 0; i < gtU8.length; i++) {
        const diff = (predU8[i] - gtU8[i]) / 255.0;
        sq += diff * diff;
    }
    const mse = Math.max(sq / gtU8.length, 1e-8);
    return -10 * Math.log10(mse);
}

function drawOverlay(ovId, splatDesc) {
    const cv = document.getElementById(ovId);
    if (!cv) return;
    const c = cv.getContext('2d');
    c.clearRect(0, 0, OV, OV);

    const lo = 0.12, hi = 0.88;
    const v = [
        [lo, lo, lo], [hi, lo, lo], [hi, hi, lo], [lo, hi, lo],
        [lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi]
    ].map(p => project3d(p[0], p[1], p[2], yaw, pitch));

    c.strokeStyle = 'rgba(215, 212, 203, 0.28)';
    c.lineWidth = 1.1;
    c.beginPath();
    [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(([a, b]) => {
        c.moveTo(v[a][0] * OV, v[a][1] * OV);
        c.lineTo(v[b][0] * OV, v[b][1] * OV);
    });
    c.stroke();

    if (!showEllipses || !splatDesc) return;
    const count = Math.floor(splatDesc.length / 10);
    for (let i = 0; i < count; i++) {
        const o = i * 10;
        const alpha = splatDesc[o + 9];
        if (alpha < 0.12) continue;
        const ux = splatDesc[o] * OV;
        const vy = splatDesc[o + 1] * OV;
        const rx = Math.min(36, Math.max(2.2, splatDesc[o + 3] * OV));
        const ry = Math.min(36, Math.max(2.2, splatDesc[o + 4] * OV));
        const theta = splatDesc[o + 5];
        const r = Math.round(splatDesc[o + 6] * 255);
        const g = Math.round(splatDesc[o + 7] * 255);
        const b = Math.round(splatDesc[o + 8] * 255);

        c.save();
        c.translate(ux, vy);
        c.rotate(theta);
        c.beginPath();
        c.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
        c.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.88)`;
        c.lineWidth = 1.15;
        c.stroke();
        c.restore();
    }
}

function setBarInstant(id, pct) {
    const el = document.getElementById(id);
    el.style.transition = 'none';
    el.style.width = `${pct}%`;
    void el.offsetWidth;
    el.style.transition = '';
}

function setBridgeState(state) {
    const bridge = document.getElementById('pipeline-bridge');
    const chip = document.getElementById('bridge-chip');
    if (!bridge || !chip) return;
    bridge.classList.remove('is-warming', 'is-seeded', 'is-pulsing');
    if (state === 'warming') {
        bridge.classList.add('is-warming');
        chip.textContent = 'σ →';
    } else if (state === 'pulsing') {
        bridge.classList.add('is-seeded', 'is-pulsing');
        chip.textContent = 'σ ✓';
    } else if (state === 'seeded') {
        bridge.classList.add('is-seeded');
        chip.textContent = 'σ ✓';
    } else {
        chip.textContent = 'σ →';
    }
}

function updateStepProgressBars() {
    if (step === 0) return;
    const blindPct = Math.min(100, Math.round((step / maxSteps) * 100));
    const nerfPct = Math.min(100, Math.round((step / WARMUP) * 100));
    const guidedPct = step <= WARMUP
        ? 0
        : Math.min(100, Math.round(((step - WARMUP) / Math.max(1, maxSteps - WARMUP)) * 100));

    document.getElementById('bar-blind').style.width = `${blindPct}%`;
    document.getElementById('bar-nerf').style.width = `${nerfPct}%`;
    document.getElementById('bar-guided').style.width = `${guidedPct}%`;
}

async function renderAllStages(expectedEpoch = runEpoch) {
    const gtRgb = renderTrue3dFrame(W, H, yaw, pitch);
    paintRgb('cv-gt', W, H, gtRgb);
    drawOverlay('ov-gt', null);
    drawOverlay('ov-nerf', null);

    const activeSession = session;
    if (!activeSession || step === 0) {
        drawOverlay('ov-blind', null);
        drawOverlay('ov-guided', null);
        return;
    }

    const nRgb = await activeSession.get_vol_nerf_turntable_render(NW, NH, yaw, pitch);
    if (expectedEpoch !== runEpoch) return;
    const bRgb = await activeSession.get_blind_turntable_render(yaw, pitch);
    if (expectedEpoch !== runEpoch) return;
    const bSplats = showEllipses ? await activeSession.get_blind_turntable_splats(yaw, pitch) : null;
    if (expectedEpoch !== runEpoch) return;

    paintRgb('cv-nerf', NW, NH, nRgb);
    paintRgb('cv-blind', W, H, bRgb);
    drawOverlay('ov-blind', bSplats);

    const dbB = computePsnrFromU8(bRgb, gtRgb);
    document.getElementById('score-blind').textContent = `${dbB.toFixed(1)} dB`;

    if (seeded) {
        const gRgb = await activeSession.get_guided_turntable_render(yaw, pitch);
        if (expectedEpoch !== runEpoch) return;
        const gSplats = showEllipses ? await activeSession.get_guided_turntable_splats(yaw, pitch) : null;
        if (expectedEpoch !== runEpoch) return;
        paintRgb('cv-guided', W, H, gRgb);
        drawOverlay('ov-guided', gSplats);

        const dbG = computePsnrFromU8(gRgb, gtRgb);
        document.getElementById('score-guided').textContent = `${dbG.toFixed(1)} dB`;
    } else {
        drawOverlay('ov-guided', null);
    }
}

async function resetSession(autoStartAfter = false) {
    const myEpoch = ++runEpoch;
    isRacing = false;
    loopBusy = false;
    seeded = false;
    step = 0;
    maxSteps = TARGET_STEPS;
    stepPill.textContent = `STEP 0 / ${maxSteps}`;
    document.getElementById('pill-gt').textContent = `K=${numViews} · 3D`;
    const capEl = document.getElementById('caption-gt');
    if (capEl) capEl.textContent = tCopy().sceneCaptions[sceneKey] || SCENES[sceneKey].caption;
    document.getElementById('status-nerf').textContent = `0/${WARMUP}`;
    document.getElementById('score-blind').textContent = '-- dB';
    document.getElementById('score-guided').textContent = tCopy().scoreWait;
    setBridgeState('idle');
    setBarInstant('bar-nerf', 0);
    setBarInstant('bar-blind', 0);
    setBarInstant('bar-guided', 0);

    for (const [id, cw, ch] of [['cv-blind', W, H], ['cv-nerf', NW, NH], ['cv-guided', W, H]]) {
        const ctx = document.getElementById(id).getContext('2d');
        ctx.fillStyle = '#0a0b0e';
        ctx.fillRect(0, 0, cw, ch);
    }

    if (!wasmReady) {
        await renderAllStages(myEpoch);
        return;
    }

    const activePoses = ALL_POSES.slice(0, numViews);
    const frameLen = W * H * 3;
    const flatRgb = new Uint8Array(numViews * frameLen);
    const flatPoses = new Float32Array(numViews * 2);

    for (let k = 0; k < numViews; k++) {
        const [yw, pt] = activePoses[k];
        flatPoses[k * 2] = yw;
        flatPoses[k * 2 + 1] = pt;
        flatRgb.set(renderTrue3dFrame(W, H, yw, pt), k * frameLen);
    }

    session = create_turntable_3d_session(W, H, numSplats, flatRgb, flatPoses);
    await renderAllStages(myEpoch);
    if (myEpoch !== runEpoch) return;
    logLine(`Scene '${SCENES[sceneKey].label}' ready: K=${numViews} views, N=${numSplats} splats (${session.get_backend_name()}).`);

    if (autoStartAfter) {
        isRacing = true;
        btnRace.textContent = tCopy().btnPause;
        btnRace.classList.add('running');
        requestAnimationFrame(raceLoop);
    } else {
        btnRace.textContent = tCopy().btnStart;
        btnRace.classList.remove('running');
    }
}

async function raceLoop() {
    if (loopBusy || !isRacing || !session) return;
    loopBusy = true;
    const myEpoch = runEpoch;
    const activeSession = session;

    try {
        step++;
        stepPill.textContent = `STEP ${step} / ${maxSteps}`;

        if (!userAdjustingCamera && !syncReducedMotionClass()) {
            yaw = ((yaw + 0.025 + Math.PI) % (2 * Math.PI)) - Math.PI;
            yawSlider.value = yaw.toFixed(2);
        }

        const lrBlind = Math.max(0.010, 0.072 * Math.pow(0.988, step - 1));
        if (step <= WARMUP) {
            setBridgeState('warming');
            activeSession.step_3d_warmup_fair(lrBlind, 0.030);
            document.getElementById('status-nerf').textContent = `${step}/${WARMUP}`;

            if (step === WARMUP) {
                const voxels = await activeSession.seed_from_3d_vol_nerf();
                if (myEpoch !== runEpoch) return;
                seeded = true;
                setBridgeState('pulsing');
                document.getElementById('status-nerf').textContent = tCopy().nerfSeeded;
                logLine(`Step ${step}: Extracted ${(voxels.length / 7) | 0} 3D voxels & seeded N=${numSplats} Gaussians.`);
            }
        } else {
            const lrGuided = Math.max(0.010, 0.072 * Math.pow(0.986, step - WARMUP - 1));
            activeSession.step_3d_race_scheduled(lrBlind, lrGuided);
        }

        updateStepProgressBars();

        if (step % 2 === 0 || step === WARMUP || step === maxSteps) {
            await renderAllStages(myEpoch);
            if (myEpoch !== runEpoch) return;
        }

        if (step >= maxSteps) {
            isRacing = false;
            btnRace.textContent = tCopy().btnMore;
            btnRace.classList.remove('running');
            logLine(`Step ${step}: Fair 3D race complete — Blind ${document.getElementById('score-blind').textContent} vs Guided ${document.getElementById('score-guided').textContent}.`);
        }
    } catch (err) {
        if (myEpoch === runEpoch) {
            console.error('[RaceLoop Error]', err);
            logLine(`Error: ${err}`);
            isRacing = false;
            btnRace.textContent = tCopy().btnResume;
            btnRace.classList.remove('running');
        }
    } finally {
        if (myEpoch === runEpoch) {
            loopBusy = false;
        }
    }

    if (isRacing && myEpoch === runEpoch) {
        setTimeout(() => requestAnimationFrame(raceLoop), 12);
    }
}

async function main() {
    applyLang(currentLang, { persist: false });
    const langBtn = document.getElementById('lang-toggle-btn');
    if (langBtn) {
        langBtn.addEventListener('click', () => {
            applyLang(currentLang === 'en' ? 'zh-TW' : 'en', { persist: true });
        });
    }

    syncModeFromLocation();
    window.addEventListener('hashchange', syncModeFromLocation);
    window.addEventListener('popstate', syncModeFromLocation);

    [tabModeLab, tabModeReport].forEach(tab => {
        if (!tab) return;
        tab.addEventListener('click', () => {
            const next = tab.dataset.mode;
            if (next !== activeMode) {
                setActiveMode(next, { updateUrl: true });
                window.scrollTo({ top: 0, behavior: 'auto' });
            }
        });
        tab.addEventListener('keydown', e => {
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                e.preventDefault();
                const next = activeMode === 'lab' ? 'report' : 'lab';
                setActiveMode(next, { updateUrl: true, focusTab: true });
            } else if (e.key === 'Home') {
                e.preventDefault();
                setActiveMode('lab', { updateUrl: true, focusTab: true });
            } else if (e.key === 'End') {
                e.preventDefault();
                setActiveMode('report', { updateUrl: true, focusTab: true });
            }
        });
    });

    document.addEventListener('click', e => {
        const trigger = e.target.closest('[data-switch-mode]');
        if (!trigger) return;
        e.preventDefault();
        const targetMode = trigger.dataset.switchMode;
        setActiveMode(targetMode, { updateUrl: true });
        window.scrollTo({ top: 0, behavior: syncReducedMotionClass() ? 'auto' : 'smooth' });
    });

    btnRace.disabled = true;
    btnRace.textContent = '⏳ Loading WASM...';
    await renderAllStages();

    let pendingStartClick = false;

    btnRace.onclick = () => {
        if (!wasmReady || !session) {
            pendingStartClick = true;
            return;
        }
        if (!isRacing && step >= maxSteps) {
            maxSteps += 80;
            stepPill.textContent = `STEP ${step} / ${maxSteps}`;
            updateStepProgressBars();
        }
        isRacing = !isRacing;
        btnRace.textContent = isRacing ? '⏸ Pause 3D Race' : (step > 0 ? '▶ Resume 3D Race' : '▶ Start Fair 3D Race');
        btnRace.classList.toggle('running', isRacing);
        if (isRacing) requestAnimationFrame(raceLoop);
    };

    btnReset.onclick = () => {
        userAdjustingCamera = false;
        resetSession(false);
    };

    setWalkthroughMotionPaused(walkthroughPaused);
    updateWalkthroughSceneUi(sceneKey);

    const motionBtn = document.getElementById('btn-walkthrough-motion');
    if (motionBtn) {
        motionBtn.addEventListener('click', () => {
            setWalkthroughMotionPaused(!walkthroughPaused);
        });
    }

    document.querySelectorAll('.beat-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            setWalkthroughBeat(tab.dataset.beat);
        });
        tab.addEventListener('keydown', e => {
            if (e.key === 'ArrowRight') {
                e.preventDefault();
                setWalkthroughBeat(activeBeat === 4 ? 1 : activeBeat + 1, { focusTab: true });
            } else if (e.key === 'ArrowLeft') {
                e.preventDefault();
                setWalkthroughBeat(activeBeat === 1 ? 4 : activeBeat - 1, { focusTab: true });
            } else if (e.key === 'Home') {
                e.preventDefault();
                setWalkthroughBeat(1, { focusTab: true });
            } else if (e.key === 'End') {
                e.preventDefault();
                setWalkthroughBeat(4, { focusTab: true });
            }
        });
    });

    async function selectSceneBidirectional(nextScene) {
        if (!SCENES[nextScene]) return;
        sceneKey = nextScene;
        document.querySelectorAll('#scene-tabs .tab-btn').forEach(b => {
            b.classList.toggle('active', b.dataset.scene === nextScene);
        });
        updateWalkthroughSceneUi(nextScene);
        await resetSession(false);
    }

    document.querySelectorAll('#scene-tabs .tab-btn').forEach(btn => {
        btn.onclick = async () => {
            await selectSceneBidirectional(btn.dataset.scene);
        };
    });

    document.querySelectorAll('.wt-scene-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
            await selectSceneBidirectional(btn.dataset.wtScene);
        });
    });

    document.querySelectorAll('#view-tabs .tab-btn').forEach(btn => {
        btn.onclick = async () => {
            numViews = parseInt(btn.dataset.views, 10);
            document.querySelectorAll('#view-tabs .tab-btn').forEach(b => b.classList.toggle('active', b === btn));
            await resetSession(false);
        };
    });

    document.querySelectorAll('#budget-tabs .tab-btn').forEach(btn => {
        btn.onclick = async () => {
            numSplats = parseInt(btn.dataset.n, 10);
            document.querySelectorAll('#budget-tabs .tab-btn').forEach(b => b.classList.toggle('active', b === btn));
            await resetSession(false);
        };
    });

    yawSlider.addEventListener('input', e => {
        userAdjustingCamera = true;
        yaw = parseFloat(e.target.value);
        if (!isRacing) renderAllStages();
    });
    yawSlider.addEventListener('change', () => { userAdjustingCamera = false; });

    pitchSlider.addEventListener('input', e => {
        userAdjustingCamera = true;
        pitch = parseFloat(e.target.value);
        if (!isRacing) renderAllStages();
    });
    pitchSlider.addEventListener('change', () => { userAdjustingCamera = false; });

    chkEllipses.addEventListener('change', e => {
        showEllipses = e.target.checked;
        if (!isRacing) renderAllStages();
    });

    try {
        await init({ module_or_path: './pkg/burn_nerf_guided_splats_bg.wasm?v=18' });
        init_panic_hook();
        wasmReady = true;
        btnRace.disabled = false;
        backendPill.textContent = tCopy().backendReady;
        logLine('Burn Flex SIMD128 WebAssembly engine initialized.');
        await resetSession(pendingStartClick);
    } catch (err) {
        console.error('[WASM Init Error]', err);
        backendPill.textContent = tCopy().backendFailed;
        logLine(`WASM initialization error: ${err}`);
    }
}

main();
