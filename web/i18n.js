/**
 * i18n.js — Bilingual localization (English default & Taiwanese Traditional Chinese 繁體中文)
 * Matching magikerwin/inside-dna conventions: ?lang=zh-TW|en query override + localStorage persistence.
 */

export const SUPPORTED_LANGS = ['en', 'zh-TW'];
const STORAGE_KEY = 'burn_3dgs_lang';

export function detectInitialLang() {
    try {
        const params = new URLSearchParams(window.location.search);
        const q = (params.get('lang') || '').trim().toLowerCase();
        if (q === 'zh-tw' || q === 'zh' || q === 'zh-hant' || q === 'tw') return 'zh-TW';
        if (q === 'en') return 'en';
    } catch (_) {}

    try {
        const saved = window.localStorage.getItem(STORAGE_KEY);
        if (saved === 'en' || saved === 'zh-TW') return saved;
    } catch (_) {}

    return 'en';
}

export function persistLang(lang) {
    try {
        window.localStorage.setItem(STORAGE_KEY, lang);
    } catch (_) {}
}

export const UI_COPY = {
    en: {
        docTitle: '3D NeRF-Guided Gaussian Splatting — Kerwin Studio · Burn (Rust)',
        langToggleLabel: '繁中',
        langToggleTitle: '切換為繁體中文',
        langToggleAria: 'Switch language to Traditional Chinese',
        btnStart: '▶ Start Fair 3D Race',
        btnPause: '⏸ Pause 3D Race',
        btnResume: '▶ Resume 3D Race',
        btnMore: '▶ +80 More Steps',
        btnLoading: '⏳ Loading WASM...',
        btnReset: '↺ Reset',
        motionPause: '⏸ Pause Motion',
        motionPlay: '▶ Play Motion',
        backendReady: '⚡ BURN SIMD128 READY',
        backendLoading: '⏳ LOADING WASM...',
        backendFailed: '⚠️ WASM LOAD FAILED',
        scoreWait: 'Wait',
        nerfSeeded: '✓ σ Seeded',
        sceneCaptions: {
            saturn: '11-part 3D Saturn + tilted ring + 2 moons with occlusion.',
            helix: '14-node intertwined double 3D spiral with continuous depth crossing.',
            cage: '14-node outer 3D frame surrounding a 100% empty interior.',
        },
        wtSceneMeta: {
            saturn: {
                blindDb: '20.37 dB',
                guidedDb: '23.86 dB (+3.48)',
                blindNote: 'Dead gradients strand splats in empty corners',
                guidedNote: 'All N splats spawn on active ring, core & moons',
                summaryHtml: 'Saturn Ring: random splats miss thin ring nodes and distant moons; volumetric seeding adds <strong>+3.48 dB</strong> in less wall-clock time.',
            },
            helix: {
                blindDb: '17.23 dB',
                guidedDb: '23.19 dB (+5.96)',
                blindNote: 'Stretched 2D impostors smear across both spirals',
                guidedNote: 'Farthest-point voxels separate both 3D strands',
                summaryHtml: '3D DNA Helix: overlapping 2D silhouettes trap random splats between spirals; volumetric seeding adds <strong>+5.96 dB</strong> and cuts runtime by 11%.',
            },
            cage: {
                blindDb: '18.20 dB',
                guidedDb: '20.64 dB (+2.44)',
                blindNote: 'Splats spawned inside hollow core get trapped',
                guidedNote: 'Ray carving clears hollow interior & seeds outer frame',
                summaryHtml: 'Hollow 3D Cage: random splats trapped inside the 100% empty interior blur novel views; volumetric seeding adds <strong>+2.44 dB</strong> and cuts runtime by 12%.',
            },
        },
    },
    'zh-TW': {
        docTitle: '3D NeRF 引導高斯潑濺 — Kerwin Studio · Burn (Rust)',
        langToggleLabel: 'EN',
        langToggleTitle: 'Switch to English',
        langToggleAria: '切換為英文',
        btnStart: '▶ 開始公平 3D 競速',
        btnPause: '⏸ 暫停 3D 競速',
        btnResume: '▶ 繼續 3D 競速',
        btnMore: '▶ 再跑 80 步',
        btnLoading: '⏳ 載入 WASM 中...',
        btnReset: '↺ 重設',
        motionPause: '⏸ 暫停動畫',
        motionPlay: '▶ 播放動畫',
        backendReady: '⚡ BURN SIMD128 就緒',
        backendLoading: '⏳ 載入 WASM 中...',
        backendFailed: '⚠️ WASM 載入失敗',
        scoreWait: '等待中',
        nerfSeeded: '✓ σ 已播種',
        sceneCaptions: {
            saturn: '11 節點 3D 土星：核心、傾斜光環與 2 顆衛星遮蔽。',
            helix: '14 節點雙股 3D 螺旋，具連續深度交錯。',
            cage: '14 節點外框包圍 100% 中空內部的 3D 籠體。',
        },
        wtSceneMeta: {
            saturn: {
                blindDb: '20.37 dB',
                guidedDb: '23.86 dB (+3.48)',
                blindNote: '空域梯度歸零，高斯球受困角落',
                guidedNote: 'N 顆高斯球精準落於核心、光環與衛星',
                summaryHtml: '土星環：隨機初始化容易漏掉細環與遠端衛星；體積密度播種提升 <strong>+3.48 dB</strong> 且耗時更短。',
            },
            helix: {
                blindDb: '17.23 dB',
                guidedDb: '23.19 dB (+5.96)',
                blindNote: '2D 剪影拉長並跨股塗抹',
                guidedNote: '最遠點體素採樣分離兩條 3D 螺旋股',
                summaryHtml: '3D DNA 雙螺旋：重疊的 2D 輪廓讓隨機高斯球卡在兩股之間；體積播種提升 <strong>+5.96 dB</strong> 並縮短 11% 時間。',
            },
            cage: {
                blindDb: '18.20 dB',
                guidedDb: '20.64 dB (+2.44)',
                blindNote: '生成於中空核心內的高斯球無法逃脫',
                guidedNote: '射線雕刻清空內部並播種於外框節點',
                summaryHtml: '中空 3D 籠體：卡在 100% 中空內部的高斯球會模糊新視角；體積播種提升 <strong>+2.44 dB</strong> 並縮短 12% 時間。',
            },
        },
    },
};

// Lossless DOM translation rules applied when switching to 'zh-TW'.
// Original English text/html/tooltips are cached automatically on first switch.
const ZH_RULES = [
    // Top bar
    ['#tab-mode-lab', 'text', '實驗室'],
    ['#tab-mode-report', 'text', '報告'],

    // Lab hero
    ['.studio-hero .telemetry-pill > span:last-child', 'html', '實驗 · <span class="hide-xs">可微分 3D 視覺 · </span>RUST + BURN 0.21'],
    ['.hero-copy h1', 'text', '3D NeRF 引導高斯潑濺'],
    ['.hero-copy p', 'html', '先以粗糙 3D 體積射線步進 NeRF <code>(x,y,z) → (RGB, σ)</code> 在 <code>[0,1]³</code> 雕刻稀疏物質，再即時播種顯式 3D 高斯潑濺。'],

    // Selectors
    ['#scene-tabs', 'prevLabel', '場景'],
    ['#view-tabs', 'prevLabel', '視角'],
    ['#budget-tabs', 'prevLabel', '預算'],
    ['.selector-container:nth-child(1) .info-trigger', 'tooltip', '選擇 3D 目標拓樸：土星環（核心＋傾斜環遮蔽）、DNA 螺旋（雙股交錯螺旋）或中空籠（100% 空心外殼）。'],
    ['.selector-container:nth-child(2) .info-trigger', 'tooltip', '監督 3D 重建的已校正 360° 相機視角數 K。K=2 會出現極線歧義；K=4 或 K=8 可完整三角化 3D 結構。'],
    ['.selector-container:nth-child(3) .info-trigger', 'tooltip', '3D 高斯球總數 N（12=緊繃、24=平衡、36=充裕）。在 N=12 時盲測易漏節點，NeRF 播種可讓每節點約配 1 顆。'],
    ['#scene-tabs .tab-btn[data-scene="saturn"]', 'text', '土星'],
    ['#scene-tabs .tab-btn[data-scene="helix"]', 'text', 'DNA 螺旋'],
    ['#scene-tabs .tab-btn[data-scene="cage"]', 'text', '中空籠'],
    ['#view-tabs .tab-btn[data-views="2"]', 'text', '2 視角'],
    ['#view-tabs .tab-btn[data-views="4"]', 'text', '4 視角'],
    ['#view-tabs .tab-btn[data-views="8"]', 'text', '8 視角'],
    ['#budget-tabs .tab-btn[data-n="12"]', 'text', '12 顆'],
    ['#budget-tabs .tab-btn[data-n="24"]', 'text', '24 顆'],
    ['#budget-tabs .tab-btn[data-n="36"]', 'text', '36 顆'],

    // Instrument header & stage tiles
    ['.instrument-card .sec-kicker', 'text', '01 · 即時 360° 轉盤實驗台'],
    ['.stages-grid .stage-tile:nth-child(1) .stage-title', 'firstText', '1. 目標 (GT)'],
    ['.stages-grid .stage-tile:nth-child(2) .stage-title', 'firstText', '2. 盲測 3DGS'],
    ['.stages-grid .stage-tile:nth-child(3) .stage-title', 'firstText', '3. 3D NeRF'],
    ['.stages-grid .stage-tile:nth-child(4) .stage-title', 'firstText', '4. 引導 3DGS'],
    ['.stages-grid .stage-tile:nth-child(1) .info-trigger', 'tooltip', '位於 [0, 1]³ 內（約 98.5% 為空氣）的真實 3D 幾何目標，由 K 個轉盤相機觀測。'],
    ['.stages-grid .stage-tile:nth-child(2) .info-trigger', 'tooltip', '從第 1 步以隨機 3D 座標訓練。落於空域的高斯球會消失，或過度擬合錯誤深度的 2D 剪影。'],
    ['.stages-grid .stage-tile:nth-child(3) .info-trigger', 'tooltip', 'VolumetricNerfModel 在粗糙 16×16 視角上每射線步進 14 個深度點，於 42 步暖身內探索 3D 密度 σ(x,y,z)。'],
    ['.stages-grid .stage-tile:nth-child(4) .info-trigger', 'tooltip', '最遠點高密度體素播種將 N 顆高斯球精準置於物體表面，再以 Kerbl 解耦位置學習率（0.1×）微調。'],
    ['.stages-grid .stage-tile:nth-child(2) .stage-caption', 'text', '隨機 3D 初始化容易漏掉細結構並在旋轉時漂移。'],
    ['.stages-grid .stage-tile:nth-child(3) .stage-caption', 'html', '射線步進 <code>[0,1]³</code>，將 <code>σ(x,y,z)</code> 播種至引導 3DGS →'],
    ['.stages-grid .stage-tile:nth-child(4) .stage-caption', 'html', '最遠點 <code>σ</code> 播種 + Kerbl 學習率鎖定 3D 幾何。'],

    // Controls
    ['label[for="yaw-slider"]', 'text', '360° 偏航'],
    ['label[for="pitch-slider"]', 'text', '3D 俯仰'],
    ['.check-pill span', 'text', '橢圓框'],

    // Section 02 · Visual Walkthrough
    ['#architecture .sec-kicker', 'text', '02 · 視覺化導覽'],
    ['#wt-tab-1 .beat-label', 'text', '失敗模式：盲測高斯陷阱'],
    ['#wt-tab-2 .beat-label', 'text', '階段 1：體積射線步進'],
    ['#wt-tab-3 .beat-label', 'text', '階段 2：3D 體素播種橋接'],
    ['#wt-tab-4 .beat-label', 'text', '階段 3：解耦位置學習率'],

    ['#wt-panel-1 .beat-question strong', 'text', '為什麼隨機 3D 高斯球會在稀疏 3D 空間失敗？'],
    ['#wt-panel-1 .beat-question span', 'html', '<code>[0, 1]³</code> 有超過 98% 是空氣：遠離物質的高斯球梯度趨近於零，或停留在錯誤深度的 2D 剪影上。'],
    ['.wt-scene-btn[data-wt-scene="saturn"]', 'text', '土星'],
    ['.wt-scene-btn[data-wt-scene="helix"]', 'text', 'DNA 螺旋'],
    ['.wt-scene-btn[data-wt-scene="cage"]', 'text', '中空籠'],
    ['#wt-panel-1 .var-chip', 'text', '空域中 ∂L/∂μ → 0'],

    ['#wt-panel-2 .beat-question strong', 'text', '42 步座標 MLP 如何在 98.5% 空氣中雕出 3D 物質？'],
    ['#wt-panel-2 .beat-question span', 'html', '每條射線沿深度取樣 <code>S = 14</code> 點並經 Fourier 特徵（<code>L = 4</code>），前景權重 <code>1 + 6 · target_rgb</code> 搭配 <code>8×</code> 消光係數。'],
    ['#wt-panel-2 .beat-summary-text', 'html', '<span class="wf-cyan">T_k</span> 剩餘射線穿透率 · <span class="wf-orange">σ_k</span> 3D 體積密度 · <span class="wf-amber">c_k</span> 取樣輻射色。'],

    ['#wt-panel-3 .beat-question strong', 'text', '如何提取 N 顆乾淨的 3D 種子而不產生黑影遮蔽物？'],
    ['#wt-panel-3 .beat-question span', 'html', '透過無自動微分 <code>.valid()</code> 查詢 <code>15³</code> 網格（<code>3,375</code> 點），排除暗邊緣（<code>lum ≥ 0.12</code>），並以輻射加權最遠點拉開間距。'],
    ['#wt-panel-3 .beat-summary-text', 'html', '<span class="wf-orange">α</span> 實體度（0=空氣, 1=實體）· <span class="wf-amber">lum</span> 亮度（<code>max(R,G,B)</code>）· <strong>s</strong> 播種優先分數。亮核心（<code>α=0.8, lum=0.9 → s=0.73</code>）勝過暗霧（<code>α=0.8, lum=0.05 → s=0.15</code>）；最遠點間距（<code>argmax d²_min·(0.35+s)</code>）可均勻覆蓋光環與衛星。'],

    ['#wt-panel-4 .beat-question strong', 'text', '為何統一 Adam 學習率會在第 1 步把種子踢離表面？'],
    ['#wt-panel-4 .beat-question span', 'html', 'Adam 首步會正規化為 <code>±lr</code>：若位置與顏色共用 <code>0.072</code>，球心會瞬間位移 <code>7.2%</code>；因此須將 <code>means</code> 解耦至 <code>0.10×</code>。'],
    ['#wt-panel-4 .beat-summary-text', 'html', '<span class="wf-amber">c_i</span> 高斯色彩 · <span class="wf-orange">α_i(p)</span> 足跡不透明度 · <span class="wf-cyan">∏(1−α_j)</span> 前向後可見度。懲罰項 <code>o · (1−mean_rgb)⁴</code> 可融化不透明黑片。'],

    // Section 03 Telemetry log
    ['details.debug-panel summary', 'text', '03 · 遙測紀錄與 Burn 後端主控台'],

    // Ceramic Technical Report Header
    ['.report-kicker', 'text', '技術報告 · Rust 與 WebAssembly 可微分 3D 視覺'],
    ['.report-header [data-switch-mode="lab"]', 'text', '開啟即時 3D 實驗室 →'],
    ['.report-title', 'text', '為何隨機 3D 高斯球在稀疏空間停滯，以及 42 步體積 NeRF 如何修正初始化'],
    ['.report-lead', 'html', '當單位立方體 <code>[0, 1]³</code> 超過 98% 為空域時，隨機初始化的 3D 高斯潑濺會將資源浪費在梯度歸零的角落與深度錯誤的 2D 剪影上。先雕刻粗糙體積輻射場再將顯式高斯球播種於高密度體素，能在更短時間內讓未見過的 360° 視角 PSNR 提升 <strong>+2.44 至 +5.96 dB</strong>。'],
    ['.report-meta-item:nth-child(1) .meta-label', 'text', '核心引擎'],
    ['.report-meta-item:nth-child(2) .meta-label', 'text', 'WASM 體積'],
    ['.report-meta-item:nth-child(2) .meta-val', 'text', '~2.0 MB 原始 · ~500 KB gzip (SIMD128)'],
    ['.report-meta-item:nth-child(3) .meta-label', 'text', '基準協定'],
    ['.report-meta-item:nth-child(3) .meta-val', 'text', 'N = 28 顆 · 4 訓練 + 4 未見 360° 視角'],
    ['.report-meta-item:nth-child(4) .meta-label', 'text', '驗證方式'],
    ['.report-meta-item:nth-child(4) .meta-val', 'text', '15 項 Rust 單元測試 · CLI / 瀏覽器一致'],

    // Quick Symbol & Formula Decoder
    ['#quick-decoder summary', 'text', '符號與公式速查表（第一次閱讀速成）'],
    ['#quick-decoder .decoder-item:nth-child(1) span', 'text', '取樣點 k 之前的剩餘光線可見度（1 = 暢通無阻，0 = 完全遮蔽）。'],
    ['#quick-decoder .decoder-item:nth-child(2) span', 'text', '體素或高斯球的密度／實體度（0 = 空氣，1 = 不透明實體）。'],
    ['#quick-decoder .decoder-item:nth-child(3) span', 'html', '亮度 <code>max(R, G, B)</code> — 讓明亮物體優先於暗背景薄霧。'],
    ['#quick-decoder .decoder-item:nth-child(4) span', 'text', '播種優先分數：同樣 α 下，亮核心（0.73）遠勝暗霧（0.15）。'],
    ['#quick-decoder .decoder-item:nth-child(5) span', 'text', '讓明亮物體像素獲得最高 7× 權重，避免 98% 黑背景主導 MSE 損失。'],
    ['#quick-decoder .decoder-item:nth-child(6) span', 'html', '反浮點懲罰：融化既不透明（<code>o</code> 高）又全黑的隱形遮蔽片。'],
    ['#quick-decoder .decoder-item:nth-child(7) span', 'text', '3D 球心座標；學習率設為顏色的 1/10，避免 Adam 首步把種子踢飛。'],
    ['#quick-decoder .decoder-item:nth-child(8) span', 'html', 'Fourier 波 <code>sin/cos(2^k π x)</code> — 讓座標 MLP 畫出銳利邊緣而非模糊色塊。'],

    // Report Section 01
    ['#view-report .report-section:nth-of-type(1) .report-sec-kicker', 'text', '01 · 失敗分析'],
    ['#view-report .report-section:nth-of-type(1) h2', 'text', '無引導 3DGS 的空域梯度陷阱'],
    ['#view-report .report-section:nth-of-type(1) .report-prose', 'text', '顯式 3D 高斯球僅在投影後的 2D 足跡與像素殘差重疊時才獲得空間梯度。缺乏 SfM 點雲時，誕生在空域角落的高斯球會因梯度極小而永久停滯，倖存的球體則容易在錯誤的 3D 深度拉長以貼合 2D 剪影。'],
    ['#view-report .report-section:nth-of-type(1) .fig-tag', 'text', '圖 1'],
    ['#view-report .report-section:nth-of-type(1) .fig-title', 'text', '三種壓力測試隨機初始化的 3D 拓樸（[0, 1]³）'],
    ['.topo-card:nth-child(1) .topo-head strong', 'text', '土星環'],
    ['.topo-card:nth-child(1) .topo-desc', 'text', '核心 + 8 顆傾斜環節點 + 2 顆衛星。隨機高斯球易受困角落並漏掉細環。'],
    ['.topo-card:nth-child(2) .topo-head strong', 'text', '3D DNA 雙螺旋'],
    ['.topo-card:nth-child(2) .topo-desc', 'text', '兩股相位差 π 的 7 節點螺旋。重疊的 2D 輪廓讓未引導球體跨越空域塗抹。'],
    ['.topo-card:nth-child(3) .topo-head strong', 'text', '中空 3D 籠體'],
    ['.topo-card:nth-child(3) .topo-desc', 'text', '8 頂點 + 6 面心包圍 100% 中空中心。誕生於內部的高斯球容易卡在殼內。'],
    ['#view-report .report-section:nth-of-type(1) .sidenote-kicker', 'text', '邊註 · 視角數量 K'],
    ['#view-report .report-section:nth-of-type(1) .report-sidenote p', 'html', '僅看訓練視角 PSNR 容易忽略深度崩塌。在實驗室切換至 <code>2 視角</code> 可觀察極線歧義：兩個相機無法區分凹環與平面偽影，而 <code>K = 4</code> 或 <code>8</code> 能三角化真實 3D 座標。'],

    // Report Section 02
    ['#view-report .report-section:nth-of-type(2) .report-sec-kicker', 'text', '02 · 混合模型公式'],
    ['#view-report .report-section:nth-of-type(2) h2', 'text', '結合體積射線步進與深度排序高斯球'],
    ['#view-report .report-section:nth-of-type(2) .report-prose', 'html', '座標 MLP 會同時查詢射線上每個點，使空域與物質從第 1 步就有非零梯度。兩種渲染器共享相同的輻射傳輸結構：穿透率 <strong class="var-cyan">T_k</strong> 隨體積密度或高斯足跡 <strong class="var-orange">σ_k, α_i</strong> 衰減，並對輻射色 <strong class="var-amber">c_k, c_i</strong> 加權積分。'],
    ['#view-report .report-section:nth-of-type(2) .fig-tag', 'text', '圖 2'],
    ['#view-report .report-section:nth-of-type(2) .fig-title', 'text', '三階段混合管線與共享 Alpha 合成公式'],
    ['.pipe-step:nth-child(1) .pipe-kicker', 'text', '階段 1 · 體積探索'],
    ['.pipe-step:nth-child(1) p', 'html', '每射線取樣 <code>S = 14</code> 點經 <code>L = 4</code> Fourier 八度（<code>24 → 32 → 32 → 4</code> MLP），前景加權 <code>1 + 6 · target_rgb</code>。'],
    ['.pipe-step:nth-child(2) .pipe-kicker', 'text', '階段 2 · 3D 體素橋接'],
    ['.pipe-step:nth-child(2) strong', 'text', '15³ 密度網格'],
    ['.pipe-step:nth-child(2) p', 'html', '以無自動微分 <code>.valid()</code> 評估 <code>3,375</code> 點，篩選 <code>lum ≥ 0.12</code> 並以 <code>argmax d²_min · (0.35 + s)</code> 選出 <code>N</code> 顆種子。'],
    ['.pipe-step:nth-child(3) .pipe-kicker', 'text', '階段 3 · 顯式精調'],
    ['.pipe-step:nth-child(3) p', 'html', '依 <code>R_x(pitch)·R_y(yaw)</code> 投影並由前而後排序，位置以 <code>0.10×</code> 解耦 Adam 學習率更新。'],
    ['.report-eq-card:nth-child(1) .eq-kicker', 'text', '1. 體積射線步進 (Volumetric Ray Marching)'],
    ['.report-eq-card:nth-child(1) .eq-key', 'html', '<span class="var-cyan">T_k</span> 取樣 k 前的穿透率 · <span class="var-orange">σ_k</span> 體積消光 · <span class="var-amber">c_k</span> 取樣色彩。'],
    ['.report-eq-card:nth-child(2) .eq-kicker', 'text', '2. 深度排序 3D 高斯 Alpha 合成'],
    ['.report-eq-card:nth-child(2) .eq-key', 'html', '<span class="var-amber">c_i</span> 高斯色彩 · <span class="var-orange">α_i(p)</span> 2D 馬氏距離足跡 · <span class="var-cyan">∏(1−α_j)</span> 前向後可見度。'],
    ['#view-report .report-section:nth-of-type(2) .sidenote-kicker', 'text', '邊註 · 融合前綴和'],
    ['#view-report .report-section:nth-of-type(2) .report-sidenote p', 'html', '循序射線迴圈會拖慢 CPU/WASM 自動微分。累計消光 <code>∑_{j &lt; k} σ_j Δt</code> 與排序後高斯穿透率皆在 Burn 內融合為三角矩陣乘法 <code>matmul</code>。'],

    // Report Section 03
    ['#view-report .report-section:nth-of-type(3) .report-sec-kicker', 'text', '03 · 實證評估'],
    ['#view-report .report-section:nth-of-type(3) h2', 'text', 'Pareto 品質與耗時增益，以及 Fourier 頻譜偏差'],
    ['#view-report .report-section:nth-of-type(3) .report-prose', 'html', '在相同步數與高斯預算（<code>N = 28</code>，4 訓練視角、4 未見 360° 測試視角）下，前 45 步投入粗糙體積射線步進可讓三種拓樸全部進入左上角 Pareto 區域：新視角 PSNR 更高且總耗時更短。'],
    ['#view-report .report-section:nth-of-type(3) .fig-tag', 'text', '圖 3'],
    ['#view-report .report-section:nth-of-type(3) .fig-title', 'text', '未見 360° PSNR 對執行時間與 Fourier 位置編碼消融'],
    ['.pe-ablation-card .pipe-kicker', 'text', '頻譜偏差消融 · 120 Adam 步'],
    ['.pe-ablation-card strong', 'text', '為何 NeRF 需要 Fourier 位置編碼'],
    ['.pe-ablation-card .topo-desc', 'html', '直接輸入原始 <code>(x, y, z)</code> 的 ReLU MLP 難以擬合銳利邊緣；映射至 <code>sin/cos(2^k π x)</code> 後即可還原高頻邊界。'],
    ['.report-table thead th:nth-child(1)', 'text', '3D 拓樸'],
    ['.report-table thead th:nth-child(2)', 'text', '盲測 3DGS (360° PSNR)'],
    ['.report-table thead th:nth-child(3)', 'text', '引導 3DGS (本方法)'],
    ['.report-table thead th:nth-child(4)', 'text', '公平 3D 增益'],
    ['.report-table tbody tr:nth-child(1) td:nth-child(1)', 'html', '<strong>土星環</strong> <span>(核心 + 傾環 + 衛星)</span>'],
    ['.report-table tbody tr:nth-child(2) td:nth-child(1)', 'html', '<strong>3D DNA 雙螺旋</strong> <span>(交錯雙螺旋)</span>'],
    ['.report-table tbody tr:nth-child(3) td:nth-child(1)', 'html', '<strong>中空 3D 籠體</strong> <span>(中空 + 外框)</span>'],
    ['.report-table tbody tr:nth-child(1) td.gain-cell', 'text', '+3.48 dB (更快)'],
    ['.report-table tbody tr:nth-child(2) td.gain-cell', 'text', '+5.96 dB (更快)'],
    ['.report-table tbody tr:nth-child(3) td.gain-cell', 'text', '+2.44 dB (更快)'],
    ['#view-report .report-section:nth-of-type(3) .sidenote-kicker', 'text', '邊註 · 一行重現基準'],
    ['#view-report .report-section:nth-of-type(3) .report-sidenote p', 'html', '可在本機 <code>Autodiff&lt;Flex&gt;</code> CPU 直接重現 3D 基準與頻譜偏差消融：'],

    // Report Section 04
    ['#view-report .report-section:nth-of-type(4) .report-sec-kicker', 'text', '04 · 工程發現'],
    ['#view-report .report-section:nth-of-type(4) h2', 'text', '從數學到行動端 WebAssembly 的四項系統經驗'],
    ['#view-report .report-section:nth-of-type(4) .report-prose', 'text', '將混合體積轉高斯訓練帶進瀏覽器端 Rust + WebAssembly 引擎時，在最佳化動態、射線採樣、黑底遮蔽與單執行緒執行上遭遇了四個關鍵問題。'],
    ['.finding-card:nth-child(1) .finding-kicker', 'text', '參數群組最佳化'],
    ['.finding-card:nth-child(1) h3', 'text', '0.10× 解耦位置學習率'],
    ['.finding-card:nth-child(1) p', 'html', 'Adam 首步會正規化為 <code>±lr</code>。透過 Burn 的 <code>GradientsParams::from_params</code> 將 <code>means</code> 設為 <code>0.10×</code>，可在顏色快速收斂時穩固 3D 種子位置。'],
    ['.finding-card:nth-child(2) .finding-kicker', 'text', '稀疏體積監督'],
    ['.finding-card:nth-child(2) h3', 'text', '前景平衡射線消光'],
    ['.finding-card:nth-child(2) p', 'html', '未加權 MSE 會讓 98.5% 空背景淹沒細小結構。將前景射線加權 <code>1 + 6 · target_rgb</code> 並搭配 <code>8×</code> 消光係數，42 步即可刻畫清晰密度峰值。'],
    ['.finding-card:nth-child(3) .finding-kicker', 'text', '黑底退化現象'],
    ['.finding-card:nth-child(3) h3', 'text', '輻射過濾播種與反浮點衰減'],
    ['.finding-card:nth-child(3) p', 'html', '黑色背景上暗色外緣體素的 <code>∂L/∂opacity ∝ rgb → 0</code>，會變成不朽黑片遮蔽物。透過輻射加權播種、<code>≥ 0.38</code> 亮度下限與暗遮蔽正則項即可徹底消除。'],
    ['.finding-card:nth-child(4) .finding-kicker', 'text', '瀏覽器 SIMD128 執行'],
    ['.finding-card:nth-child(4) h3', 'text', '4×–7× 行動端 WASM 加速迴圈'],
    ['.finding-card:nth-child(4) p', 'html', '結合 4 視角批次、雙線性 <code>36×36</code> 損失網格、無自動微分 <code>.valid()</code> 畫面渲染與 <code>+simd128</code>，不需 30 MB WebGPU shader 即可在手機流暢運行。'],
    ['#view-report .report-section:nth-of-type(4) .sidenote-kicker', 'text', '邊註 · 分目標建置 Crate'],
    ['#view-report .report-section:nth-of-type(4) .report-sidenote p', 'html', '<code>Cargo.toml</code> 依目標分流：原生 CLI 支援 <code>burn-wgpu</code>（<code>--gpu</code>），<code>wasm32</code> 則編譯純 <code>Autodiff&lt;Flex&gt;</code> + <code>+simd128</code> 以避免手機 WebGPU 停頓。'],
    ['#view-report .report-section:nth-of-type(4) [data-switch-mode="lab"]', 'text', '回到即時 3D 實驗室測試 →'],
];

const enCache = new Map();

function readTarget(el, kind) {
    if (kind === 'text') return el.textContent;
    if (kind === 'html') return el.innerHTML;
    if (kind === 'tooltip') return el.getAttribute('data-tooltip') || '';
    if (kind === 'prevLabel') {
        const label = el.previousElementSibling;
        return label?.firstChild?.nodeType === Node.TEXT_NODE ? label.firstChild.nodeValue : '';
    }
    if (kind === 'firstText') {
        return el.firstChild?.nodeType === Node.TEXT_NODE ? el.firstChild.nodeValue : '';
    }
    return '';
}

function writeTarget(el, kind, value) {
    if (kind === 'text') {
        el.textContent = value;
    } else if (kind === 'html') {
        el.innerHTML = value;
    } else if (kind === 'tooltip') {
        el.setAttribute('data-tooltip', value);
    } else if (kind === 'prevLabel') {
        const label = el.previousElementSibling;
        if (label?.firstChild?.nodeType === Node.TEXT_NODE) {
            label.firstChild.nodeValue = `${value} `;
        }
    } else if (kind === 'firstText') {
        if (el.firstChild?.nodeType === Node.TEXT_NODE) {
            el.firstChild.nodeValue = `${value} `;
        }
    }
}

export function applyStaticTranslations(lang) {
    const isZh = lang === 'zh-TW';
    const copy = UI_COPY[isZh ? 'zh-TW' : 'en'];

    document.documentElement.lang = isZh ? 'zh-Hant-TW' : 'en';
    document.title = copy.docTitle;

    const langBtn = document.getElementById('lang-toggle-btn');
    if (langBtn) {
        langBtn.textContent = copy.langToggleLabel;
        langBtn.title = copy.langToggleTitle;
        langBtn.setAttribute('aria-label', copy.langToggleAria);
    }

    for (let i = 0; i < ZH_RULES.length; i++) {
        const [selector, kind, zhValue] = ZH_RULES[i];
        const el = document.querySelector(selector);
        if (!el) continue;
        const key = `${i}:${selector}:${kind}`;
        if (!enCache.has(key)) {
            enCache.set(key, readTarget(el, kind));
        }
        writeTarget(el, kind, isZh ? zhValue : enCache.get(key));
    }
}
