(() => {
  'use strict';

  const LAKH = 100000;
  const FIFTY_LAKH = 5000000;
  const CRORE = 10000000;
  const PAGE_STEP = 60;
  const GAUGE_ARC_LEN = 270.18;

  const inrFormatter = new Intl.NumberFormat('en-IN', {
    style: 'currency',
    currency: 'INR',
    maximumFractionDigits: 2,
  });

  const state = {
    benchmark: null,
    csvResult: null,
    selectedCmModel: 'pytorch_ae',
    aeOptimalThreshold: 0.5,
    threshold: 0.5,
    activeView: 'ledger',
    ledgerFilter: 'all',
    searchQuery: '',
    visibleLimit: PAGE_STEP,
    expandedRowNum: null,
    lastCsvPayload: null,
    lossHistory: [],
  };

  const els = {
    statusDot: document.getElementById('status-dot'),
    engineStatus: document.getElementById('engine-status'),
    navPills: document.querySelectorAll('[data-nav]'),
    csvBadge: document.getElementById('csv-badge'),
    exportCsvBtn: document.getElementById('export-csv-btn'),
    retrainBtn: document.getElementById('retrain-btn'),

    stageHeading: document.getElementById('stage-heading'),
    stageSubtitle: document.getElementById('stage-subtitle'),
    thresholdSlider: document.getElementById('threshold-slider'),
    thresholdValue: document.getElementById('threshold-value'),
    thresholdImpact: document.getElementById('threshold-impact'),
    useOptimalBtn: document.getElementById('use-optimal-btn'),
    statWinner: document.getElementById('stat-winner'),
    statFeatures: document.getElementById('stat-features'),

    viewLedger: document.getElementById('view-ledger'),
    viewScorer: document.getElementById('view-scorer'),
    viewLab: document.getElementById('view-lab'),
    viewSim: document.getElementById('view-sim'),

    csvDropzone: document.getElementById('csv-dropzone'),
    csvFileInput: document.getElementById('csv-file-input'),
    sampleCsvBtn: document.getElementById('sample-csv-btn'),
    downloadSampleBtn: document.getElementById('download-sample-btn'),
    csvContamination: document.getElementById('csv-contamination'),
    csvEpochs: document.getElementById('csv-epochs'),
    csvPasteInput: document.getElementById('csv-paste-input'),
    analyzeCsvBtn: document.getElementById('analyze-csv-btn'),
    csvColChips: document.getElementById('csv-col-chips'),

    csvRowCount: document.getElementById('csv-row-count'),
    csvFlaggedCount: document.getElementById('csv-flagged-count'),
    csvFlaggedPct: document.getElementById('csv-flagged-pct'),
    csvMaxScore: document.getElementById('csv-max-score'),
    csvHighvalCount: document.getElementById('csv-highval-count'),

    filterAllBtn: document.getElementById('filter-all-btn'),
    filterFlaggedBtn: document.getElementById('filter-flagged-btn'),
    filterHighvalBtn: document.getElementById('filter-highval-btn'),
    ledgerCountInfo: document.getElementById('ledger-count-info'),
    ledgerSearch: document.getElementById('ledger-search'),
    ledgerRows: document.getElementById('ledger-rows'),
    ledgerFooter: document.getElementById('ledger-footer'),
    ledgerLoadMore: document.getElementById('ledger-load-more'),

    presetNormalBtn: document.getElementById('preset-normal-btn'),
    presetTravelBtn: document.getElementById('preset-travel-btn'),
    presetFraudBtn: document.getElementById('preset-fraud-btn'),
    presetLakh50Btn: document.getElementById('preset-lakh50-btn'),
    amountChips: document.getElementById('amount-chips'),
    txAmountInr: document.getElementById('tx-amount-inr'),

    scoreForm: document.getElementById('score-form'),
    scoreBtn: document.getElementById('score-btn'),
    txAmount: document.getElementById('tx-amount'),
    txCategory: document.getElementById('tx-category'),
    txHour: document.getElementById('tx-hour'),
    txMerchantRisk: document.getElementById('tx-merchant-risk'),
    txDistance: document.getElementById('tx-distance'),
    txVelocity: document.getElementById('tx-velocity'),
    txDeviceMismatch: document.getElementById('tx-device-mismatch'),
    txIntl: document.getElementById('tx-intl'),

    scoreVerdictBadge: document.getElementById('score-verdict-badge'),
    scoreGaugeArc: document.getElementById('score-gauge-arc'),
    scoreGaugePct: document.getElementById('score-gauge-pct'),
    scoreEnsemble: document.getElementById('score-ensemble'),
    scoreRawMse: document.getElementById('score-raw-mse'),
    scoreLogregVal: document.getElementById('score-logreg-val'),
    scoreLogregBar: document.getElementById('score-logreg-bar'),
    scoreIsoVal: document.getElementById('score-iso-val'),
    scoreIsoBar: document.getElementById('score-iso-bar'),
    scoreTorchVal: document.getElementById('score-torch-val'),
    scoreTorchBar: document.getElementById('score-torch-bar'),

    benchmarkCards: document.getElementById('benchmark-cards'),
    lossSvg: document.getElementById('loss-svg'),
    lossSummary: document.getElementById('loss-summary'),
    lossFooter: document.getElementById('loss-footer'),
    lossTooltip: document.getElementById('loss-tooltip'),
    cmModelTabs: document.getElementById('cm-model-tabs'),
    cmTn: document.getElementById('cm-tn'),
    cmFp: document.getElementById('cm-fp'),
    cmFn: document.getElementById('cm-fn'),
    cmTp: document.getElementById('cm-tp'),
    cmRates: document.getElementById('cm-rates'),

    cfgSamples: document.getElementById('cfg-samples'),
    cfgFraudRate: document.getElementById('cfg-fraud-rate'),
    cfgEpochs: document.getElementById('cfg-epochs'),
    cfgSeed: document.getElementById('cfg-seed'),
    trainSynBtn: document.getElementById('train-syn-btn'),
    statSplit: document.getElementById('stat-split'),
    statFraudRate: document.getElementById('stat-fraud-rate'),
  };

  const sectionMap = {
    ledger: els.viewLedger,
    scorer: els.viewScorer,
    lab: els.viewLab,
    sim: els.viewSim,
  };

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatINR(num) {
    if (!Number.isFinite(num)) return '—';
    return inrFormatter.format(num);
  }

  function formatIndianScale(num) {
    if (!Number.isFinite(num)) return '';
    if (num >= CRORE) return `${(num / CRORE).toFixed(2)} Cr`;
    if (num >= LAKH) return `${(num / LAKH).toFixed(2)} Lakh`;
    return '';
  }

  function parseNumericVal(rawVal) {
    if (rawVal === null || rawVal === undefined) return NaN;
    const cleaned = String(rawVal).replace(/[₹$€£,\s]/g, '');
    if (!cleaned) return NaN;
    const num = Number(cleaned);
    return Number.isFinite(num) ? num : NaN;
  }

  function extractRowMonetaryMax(row) {
    const raw = row.raw || {};
    let maxVal = 0;
    for (const [k, v] of Object.entries(raw)) {
      if (/amount|debit|credit|inr|value|transfer|wire|balance/i.test(k)) {
        const n = Math.abs(parseNumericVal(v));
        if (Number.isFinite(n) && n > maxVal) maxVal = n;
      }
    }
    return maxVal;
  }

  function updateAmountReadout() {
    const val = Number(els.txAmount.value);
    if (!Number.isFinite(val) || val <= 0) {
      els.txAmountInr.textContent = '₹0.00';
      return;
    }
    const scale = formatIndianScale(val);
    els.txAmountInr.textContent = scale ? `${formatINR(val)} (${scale})` : formatINR(val);
  }

  function setStatus(text, mode = 'busy') {
    els.engineStatus.textContent = text;
    els.statusDot.className = 'status-dot' + (mode === 'ready' ? ' ready' : mode === 'error' ? ' error' : '');
  }

  function switchView(view) {
    if (!sectionMap[view]) return;
    state.activeView = view;

    els.navPills.forEach((btn) => {
      const isActive = btn.dataset.nav === view;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
    });

    Object.entries(sectionMap).forEach(([key, sec]) => {
      const active = key === view;
      sec.hidden = !active;
      if (active) {
        sec.style.animation = 'none';
        void sec.offsetWidth;
        sec.style.animation = '';
      }
    });

    if (view === 'ledger') {
      els.stageHeading.textContent = state.csvResult ? state.csvResult.filename : 'Account & Balance Sheet Scanner';
      els.stageSubtitle.textContent = 'IsolationForest + PyTorch Autoencoder Reconstruction across Indian Rupee ledgers and ₹50L+ transfers';
    } else if (view === 'scorer') {
      els.stageHeading.textContent = 'Live Transaction Scorer';
      els.stageSubtitle.textContent = 'Real-time ensemble risk scoring across Scikit-learn and PyTorch up to ₹1,00,00,000 (₹1 Cr)';
    } else if (view === 'lab') {
      els.stageHeading.textContent = 'Model Lab & Telemetry';
      els.stageSubtitle.textContent = 'PR-AUC benchmarks, PyTorch Autoencoder MSE convergence, and threshold confusion matrix';
    } else {
      els.stageHeading.textContent = 'Synthetic Simulation & Pipeline';
      els.stageSubtitle.textContent = 'Configure leak-free stratified transaction generation and retrain all 3 detectors';
    }
  }

  function updateThresholdImpact() {
    if (state.csvResult) {
      const thresh = state.threshold;
      const flaggedAtThresh = state.csvResult.rows.filter(
        (r) => r.ensemble_score >= thresh || r.torch_score >= thresh
      ).length;
      const opt = state.aeOptimalThreshold;
      const flaggedAtOpt = state.csvResult.rows.filter(
        (r) => r.ensemble_score >= opt || r.torch_score >= opt
      ).length;
      const diff = flaggedAtThresh - flaggedAtOpt;
      const diffText = diff === 0 ? 'matches AE optimal' : `${diff > 0 ? '+' : ''}${diff} vs AE optimal (${opt.toFixed(2)})`;
      els.thresholdImpact.textContent = `${flaggedAtThresh} flagged (${diffText})`;
    } else {
      els.thresholdImpact.textContent = `AE Optimal F1: ${state.aeOptimalThreshold.toFixed(2)} · Synced across all views`;
    }
  }

  function renderLossCurve(training) {
    const history = training?.loss_history || [];
    state.lossHistory = history;
    if (!history.length) return;

    const w = 540;
    const h = 220;
    const padL = 52;
    const padR = 18;
    const padT = 16;
    const padB = 30;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const minLoss = Math.min(...history);
    const maxLoss = Math.max(...history);
    const span = Math.max(maxLoss - minLoss, 1e-6);

    const pts = history.map((val, idx) => {
      const x = padL + (idx / Math.max(history.length - 1, 1)) * plotW;
      const y = padT + plotH - ((val - minLoss) / span) * plotH;
      return { x, y, epoch: idx + 1, val };
    });

    const linePoints = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
    const areaPath =
      `M ${pts[0].x.toFixed(1)},${padT + plotH} ` +
      pts.map((p) => `L ${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ') +
      ` L ${pts[pts.length - 1].x.toFixed(1)},${padT + plotH} Z`;

    const yTicks = [0, 0.5, 1].map((t) => {
      const v = minLoss + t * span;
      const y = padT + plotH - t * plotH;
      return `
        <line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="rgba(15,23,42,0.08)" stroke-dasharray="3 3"/>
        <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#6e6e73" font-size="10.5" font-family="ui-monospace, monospace">${v.toFixed(3)}</text>
      `;
    }).join('');

    const midEpoch = Math.max(1, Math.round(history.length / 2));
    const xTicks = [
      { idx: 0, label: 'Ep 1' },
      { idx: Math.min(history.length - 1, midEpoch - 1), label: `Ep ${midEpoch}` },
      { idx: history.length - 1, label: `Ep ${history.length}` },
    ]
      .filter((t, i, arr) => i === arr.findIndex((o) => o.idx === t.idx))
      .map((t) => {
        const p = pts[t.idx];
        return `<text x="${p.x.toFixed(1)}" y="${h - 8}" text-anchor="middle" fill="#6e6e73" font-size="10.5" font-family="ui-monospace, monospace">${t.label}</text>`;
      })
      .join('');

    const hoverDots = pts
      .map(
        (p) =>
          `<circle class="loss-hit" data-epoch="${p.epoch}" data-loss="${p.val.toFixed(5)}" cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="8" fill="transparent" style="cursor:crosshair" />`
      )
      .join('');

    els.lossSvg.innerHTML = `
      <defs>
        <linearGradient id="lossGrad" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stop-color="#7c3aed" stop-opacity="0.26"/>
          <stop offset="100%" stop-color="#7c3aed" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      ${yTicks}
      ${xTicks}
      <path d="${areaPath}" fill="url(#lossGrad)"/>
      <polyline points="${linePoints}" fill="none" stroke="#7c3aed" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="${pts[0].x.toFixed(1)}" cy="${pts[0].y.toFixed(1)}" r="4" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>
      <circle cx="${pts[pts.length - 1].x.toFixed(1)}" cy="${pts[pts.length - 1].y.toFixed(1)}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="1.5"/>
      ${hoverDots}
    `;

    els.lossSummary.textContent = `${training.initial_loss.toFixed(3)} → ${training.final_loss.toFixed(3)}`;
    els.lossFooter.textContent = `${training.epochs} epochs`;
  }

  function renderBenchmarkCards(benchmark) {
    state.benchmark = benchmark;
    const winner = benchmark.best_pr_auc_model;
    els.statWinner.textContent = winner;

    const aeModel = benchmark.models.find((m) => m.key === 'pytorch_ae');
    if (aeModel) {
      state.aeOptimalThreshold = aeModel.optimal_threshold;
    }

    els.benchmarkCards.innerHTML = benchmark.models
      .map((m) => {
        const isWinner = m.name === winner;
        return `
          <article class="bench-card ${isWinner ? 'winner' : ''}">
            <div class="bench-head">
              <span class="bench-name">${esc(m.name)}</span>
              <span class="bench-sub mono">${isWinner ? 'Top PR-AUC' : `${m.train_ms} ms`}</span>
            </div>
            <div class="bench-nums mono">
              <div><span>PR-AUC</span><strong>${m.pr_auc.toFixed(3)}</strong></div>
              <div><span>ROC</span><strong>${m.roc_auc.toFixed(3)}</strong></div>
              <div><span>F1</span><strong>${m.f1.toFixed(3)}</strong></div>
              <div><span>Recall</span><strong>${(m.recall * 100).toFixed(0)}%</strong></div>
            </div>
          </article>
        `;
      })
      .join('');

    renderConfusionMatrix();
    updateThresholdImpact();
  }

  function renderConfusionMatrix() {
    if (!state.benchmark) return;
    const model = state.benchmark.models.find((m) => m.key === state.selectedCmModel) || state.benchmark.models[0];
    if (!model) return;
    const cm = model.confusion_matrix;
    els.cmTn.textContent = cm.tn.toLocaleString();
    els.cmFp.textContent = cm.fp.toLocaleString();
    els.cmFn.textContent = cm.fn.toLocaleString();
    els.cmTp.textContent = cm.tp.toLocaleString();
    els.cmRates.textContent =
      `${model.name} · Precision ${(model.precision * 100).toFixed(1)}% · Recall ${(model.recall * 100).toFixed(1)}% · F1 ${model.f1.toFixed(3)}`;
  }

  function renderCsvResults(data) {
    state.csvResult = data;
    state.visibleLimit = PAGE_STEP;
    state.expandedRowNum = null;
    els.exportCsvBtn.disabled = false;

    els.csvRowCount.textContent = data.row_count.toLocaleString();
    els.csvMaxScore.textContent = `${(data.summary.max_score * 100).toFixed(1)}%`;

    const highValCount = data.rows.filter((r) => extractRowMonetaryMax(r) >= FIFTY_LAKH).length;
    els.csvHighvalCount.textContent = highValCount.toLocaleString();

    const cols = data.detected_columns;
    const chips = [
      ...cols.numeric.map((c) => `<span class="col-chip mono">num: ${esc(c)}</span>`),
      ...cols.date.map((c) => `<span class="col-chip mono">date: ${esc(c)}</span>`),
      ...cols.categorical.map((c) => `<span class="col-chip mono">cat: ${esc(c)}</span>`),
      ...cols.text.map((c) => `<span class="col-chip mono">txt: ${esc(c)}</span>`),
    ];
    if (highValCount > 0) {
      chips.unshift(`<span class="col-chip mono" style="color:var(--blue);border-color:rgba(0,113,227,0.3);">₹50L+: ${highValCount}</span>`);
    }
    els.csvColChips.innerHTML = chips.join('');

    renderLossCurve(data.pytorch_training);
    renderLedgerRows();
    updateThresholdImpact();
    if (state.activeView === 'ledger') {
      els.stageHeading.textContent = data.filename;
    }
  }

  function pickLedgerColumns(row) {
    const raw = row.raw || {};
    const entries = Object.entries(raw);
    const findEntry = (re) => entries.find(([k]) => re.test(k));

    const dateEntry = findEntry(/date|time|timestamp/i);
    const descEntry = findEntry(/desc|merchant|narration|memo|party|payee/i);
    const acctEntry = findEntry(/account|acct|category|cat|type/i);
    const debitEntry = findEntry(/debit|outflow|withdrawal|amount/i);
    const creditEntry = findEntry(/credit|inflow|deposit/i);
    const balEntry = findEntry(/balance|bal/i);

    let amtVal = NaN;
    let amtLabel = '';
    if (debitEntry && parseNumericVal(debitEntry[1]) > 0) {
      amtVal = parseNumericVal(debitEntry[1]);
      amtLabel = debitEntry[0];
    } else if (creditEntry && parseNumericVal(creditEntry[1]) > 0) {
      amtVal = parseNumericVal(creditEntry[1]);
      amtLabel = creditEntry[0];
    } else if (debitEntry) {
      amtVal = parseNumericVal(debitEntry[1]);
      amtLabel = debitEntry[0];
    } else {
      const firstNum = entries.find(([, v]) => Number.isFinite(parseNumericVal(v)));
      if (firstNum) {
        amtVal = parseNumericVal(firstNum[1]);
        amtLabel = firstNum[0];
      }
    }

    const balVal = balEntry ? parseNumericVal(balEntry[1]) : NaN;
    return {
      date: dateEntry ? dateEntry[1] : '—',
      acct: acctEntry ? acctEntry[1] : (entries[0]?.[1] || '—'),
      desc: descEntry ? descEntry[1] : (entries[1]?.[1] || 'Transaction'),
      amtVal,
      amtLabel,
      balVal,
    };
  }

  function renderLedgerRows() {
    if (!state.csvResult) return;
    const q = state.searchQuery.trim().toLowerCase();
    const thresh = state.threshold;

    const flaggedDynamic = state.csvResult.rows.filter(
      (r) => r.ensemble_score >= thresh || r.torch_score >= thresh
    ).length;
    els.csvFlaggedCount.textContent = flaggedDynamic.toLocaleString();
    els.csvFlaggedPct.textContent = `${((flaggedDynamic / Math.max(1, state.csvResult.row_count)) * 100).toFixed(1)}%`;
    els.csvBadge.textContent = `${flaggedDynamic} flagged / ${state.csvResult.row_count} rows`;

    const visible = state.csvResult.rows.filter((r) => {
      const isFlagged = r.ensemble_score >= thresh || r.torch_score >= thresh;
      if (state.ledgerFilter === 'flagged' && !isFlagged) return false;
      if (state.ledgerFilter === 'highval' && extractRowMonetaryMax(r) < FIFTY_LAKH) return false;
      if (!q) return true;
      const hay = (JSON.stringify(r.raw) + ' ' + r.reasons.join(' ')).toLowerCase();
      return hay.includes(q);
    });

    if (!visible.length) {
      els.ledgerCountInfo.textContent = '0 matching rows';
      els.ledgerFooter.hidden = true;
      els.ledgerRows.innerHTML = '<div class="empty-state">No rows match the current threshold, filter, or search query.</div>';
      return;
    }

    const slice = visible.slice(0, state.visibleLimit);
    els.ledgerCountInfo.textContent = `Showing ${slice.length} of ${visible.length} rows`;
    els.ledgerFooter.hidden = visible.length <= slice.length;
    if (!els.ledgerFooter.hidden) {
      const remaining = visible.length - slice.length;
      els.ledgerLoadMore.textContent = `Show ${Math.min(PAGE_STEP, remaining)} more (${remaining} remaining)`;
    }

    const headerHtml = `
      <div class="ledger-head-row" aria-hidden="true">
        <span>Status</span>
        <span>Date &amp; Account</span>
        <span>Description / Driver</span>
        <span class="align-right">Amount (₹)</span>
        <span class="align-right">Balance (₹)</span>
        <span class="align-right">Ensemble Risk</span>
      </div>
    `;

    const rowsHtml = slice
      .map((r) => {
        const isFlagged = r.ensemble_score >= thresh || r.torch_score >= thresh;
        const isExpanded = state.expandedRowNum === r.row_num;
        const cols = pickLedgerColumns(r);
        const maxMon = extractRowMonetaryMax(r);
        const isFiftyLakhPlus = maxMon >= FIFTY_LAKH;
        const badgeText = maxMon >= CRORE ? '₹1Cr+' : isFiftyLakhPlus ? '₹50L+' : '';

        const kvHtml = Object.entries(r.raw || {})
          .map(
            ([k, v]) => `
              <div class="drawer-kv">
                <span>${esc(k)}</span>
                <strong class="mono">${esc(v || '—')}</strong>
              </div>
            `
          )
          .join('');

        const reasonsHtml = r.reasons.length
          ? `<div class="drawer-reasons">Anomaly Drivers: ${r.reasons.map(esc).join(' · ')}</div>`
          : '';

        return `
          <div class="ledger-item ${isFlagged ? 'is-flagged' : ''}">
            <button type="button" class="ledger-row-btn" data-row-num="${r.row_num}" aria-expanded="${isExpanded}">
              <div class="row-status-col">
                <span class="risk-tag ${isFlagged ? 'flagged' : 'normal'}">${isFlagged ? 'FLAGGED' : 'NORMAL'}</span>
                <span class="row-num-label mono">Row #${r.row_num}</span>
              </div>
              <div>
                <div class="cell-primary">${esc(cols.acct)}</div>
                <div class="cell-sub mono">${esc(cols.date)}</div>
              </div>
              <div>
                <div class="cell-primary">${esc(cols.desc)}</div>
                <div class="cell-sub">${esc(r.reasons[0] || 'Within learned normal manifold')}</div>
              </div>
              <div class="cell-amount mono">
                <span class="amt-main">${Number.isFinite(cols.amtVal) ? formatINR(cols.amtVal) : '—'}</span>
                ${badgeText ? `<span class="badge-lakh">${badgeText}</span>` : `<span class="score-sub">${esc(cols.amtLabel || '')}</span>`}
              </div>
              <div class="cell-amount mono">
                <span class="amt-main">${Number.isFinite(cols.balVal) ? formatINR(cols.balVal) : '—'}</span>
                <span class="score-sub">MSE ${r.raw_mse.toFixed(3)}</span>
              </div>
              <div class="cell-scores mono">
                <span class="score-main ${isFlagged ? 'is-high' : ''}">${(r.ensemble_score * 100).toFixed(1)}%</span>
                <span class="score-sub">Iso ${(r.iso_score * 100).toFixed(0)}% · AE ${(r.torch_score * 100).toFixed(0)}%</span>
              </div>
            </button>
            <div class="ledger-drawer" ${isExpanded ? '' : 'hidden'}>
              <div class="drawer-grid">${kvHtml}</div>
              ${reasonsHtml}
            </div>
          </div>
        `;
      })
      .join('');

    els.ledgerRows.innerHTML = headerHtml + rowsHtml;
  }

  async function analyzeCsv(csvText, filename = 'statement.csv') {
    if (!csvText || csvText.trim().length < 10) {
      setStatus('Paste or select a non-empty CSV first', 'error');
      return;
    }
    state.lastCsvPayload = { csvText, filename };
    els.analyzeCsvBtn.disabled = true;
    els.sampleCsvBtn.disabled = true;
    setStatus(`Scanning ${filename} with PyTorch + IsolationForest…`, 'busy');

    try {
      const res = await fetch('/api/analyze-csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filename,
          csv_text: csvText,
          threshold: state.threshold,
          contamination: (Number(els.csvContamination.value) || 7) / 100,
          epochs: Number(els.csvEpochs.value) || 28,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `CSV analysis failed (${res.status})`);
      renderCsvResults(data);
      switchView('ledger');
      setStatus(`Scanned ${data.row_count} rows · ${data.feature_dims} features`, 'ready');
    } catch (err) {
      setStatus(err.message || 'CSV error', 'error');
    } finally {
      els.analyzeCsvBtn.disabled = false;
      els.sampleCsvBtn.disabled = false;
    }
  }

  async function loadSampleCsv(downloadOnly = false) {
    try {
      const res = await fetch('/api/sample-csv');
      const data = await res.json();
      if (downloadOnly) {
        const blob = new Blob([data.csv_text], { type: 'text/csv;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = data.filename;
        a.click();
        URL.revokeObjectURL(url);
        return;
      }
      els.csvPasteInput.value = data.csv_text;
      await analyzeCsv(data.csv_text, data.filename);
    } catch (err) {
      setStatus(err.message || 'Failed to load sample CSV', 'error');
    }
  }

  function exportAnnotatedCsv() {
    if (!state.csvResult) return;
    const headers = [
      ...state.csvResult.detected_columns.headers,
      'ensemble_score',
      'isoforest_score',
      'pytorch_ae_score',
      'pytorch_raw_mse',
      'flagged',
      'drivers',
    ];
    const escCsv = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
    const lines = [headers.map(escCsv).join(',')];
    for (const r of state.csvResult.rows) {
      const isFlagged = r.ensemble_score >= state.threshold || r.torch_score >= state.threshold;
      const baseVals = state.csvResult.detected_columns.headers.map((h) => r.raw[h] ?? '');
      lines.push(
        [
          ...baseVals,
          r.ensemble_score,
          r.iso_score,
          r.torch_score,
          r.raw_mse,
          isFlagged ? 'YES' : 'NO',
          r.reasons.join('; '),
        ]
          .map(escCsv)
          .join(',')
      );
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sentinel_scored_${state.csvResult.filename}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function runTrain() {
    els.retrainBtn.disabled = true;
    els.trainSynBtn.disabled = true;
    setStatus('Training Scikit-learn & PyTorch…', 'busy');
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          n_samples: Number(els.cfgSamples.value) || 6000,
          fraud_rate: (Number(els.cfgFraudRate.value) || 2.5) / 100,
          epochs: Number(els.cfgEpochs.value) || 28,
          seed: Number(els.cfgSeed.value) || 42,
          threshold: state.threshold,
        }),
      });
      if (!res.ok) throw new Error(`Train failed (${res.status})`);
      const data = await res.json();

      els.statSplit.textContent = `${data.dataset.train_samples}/${data.dataset.val_samples}/${data.dataset.test_samples}`;
      els.statFraudRate.textContent = `${(data.dataset.fraud_rate * 100).toFixed(1)}%`;
      els.statFeatures.textContent = `${data.dataset.feature_count} dims`;

      if (!state.csvResult) {
        renderLossCurve(data.pytorch_training);
      }
      renderBenchmarkCards(data.benchmark);
      setStatus(`Ready · ${data.dataset.total_samples.toLocaleString()} txns`, 'ready');
      await runScore();
    } catch (err) {
      setStatus(err.message || 'Training error', 'error');
    } finally {
      els.retrainBtn.disabled = false;
      els.trainSynBtn.disabled = false;
    }
  }

  async function updateThreshold(val) {
    state.threshold = Number(val);
    els.thresholdSlider.value = state.threshold.toFixed(2);
    els.thresholdValue.textContent = state.threshold.toFixed(2);
    renderLedgerRows();
    updateThresholdImpact();
    try {
      const res = await fetch('/api/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold: state.threshold }),
      });
      if (res.ok) {
        renderBenchmarkCards(await res.json());
      }
      await runScore();
    } catch {
      // Keep UI responsive
    }
  }

  async function runScore(event) {
    if (event) event.preventDefault();
    updateAmountReadout();
    els.scoreBtn.disabled = true;
    try {
      const res = await fetch('/api/score', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          amount: Number(els.txAmount.value),
          category: els.txCategory.value,
          hour_of_day: Number(els.txHour.value),
          merchant_risk: Number(els.txMerchantRisk.value),
          distance_from_home_km: Number(els.txDistance.value),
          velocity_1h: Number(els.txVelocity.value),
          device_mismatch: els.txDeviceMismatch.checked ? 1 : 0,
          intl_flag: els.txIntl.checked ? 1 : 0,
          threshold: state.threshold,
        }),
      });
      if (!res.ok) throw new Error(`Score failed (${res.status})`);
      const data = await res.json();

      const tone = data.verdict === 'HIGH_RISK' ? 'high' : data.verdict === 'ELEVATED_ANOMALY' ? 'elevated' : 'normal';
      els.scoreVerdictBadge.textContent = data.verdict.replace('_', ' ');
      els.scoreVerdictBadge.className = `verdict-badge ${tone}`;

      const pct = Math.min(100, Math.max(0, data.ensemble_score * 100));
      els.scoreGaugePct.textContent = `${pct.toFixed(1)}%`;
      els.scoreGaugeArc.setAttribute('class', `gauge-fill ${tone}`);
      els.scoreGaugeArc.style.strokeDashoffset = (GAUGE_ARC_LEN * (1 - pct / 100)).toFixed(2);

      els.scoreEnsemble.textContent = `Ensemble: ${pct.toFixed(1)}% (${data.votes_flagged}/3 flagged)`;
      els.scoreRawMse.textContent = data.scores.pytorch_ae.raw_mse.toFixed(4);

      const lr = data.scores.logreg;
      const iso = data.scores.isoforest;
      const pt = data.scores.pytorch_ae;

      els.scoreLogregVal.textContent = `${(lr.score * 100).toFixed(1)}% ${lr.flagged ? '· FLAGGED' : '· OK'}`;
      els.scoreLogregBar.style.width = `${Math.round(lr.score * 100)}%`;
      els.scoreIsoVal.textContent = `${(iso.score * 100).toFixed(1)}% ${iso.flagged ? '· FLAGGED' : '· OK'}`;
      els.scoreIsoBar.style.width = `${Math.round(iso.score * 100)}%`;
      els.scoreTorchVal.textContent = `${(pt.score * 100).toFixed(1)}% ${pt.flagged ? '· FLAGGED' : '· OK'}`;
      els.scoreTorchBar.style.width = `${Math.round(pt.score * 100)}%`;
    } catch (err) {
      setStatus(err.message || 'Scoring error', 'error');
    } finally {
      els.scoreBtn.disabled = false;
    }
  }

  function applyPreset(preset) {
    if (preset === 'normal') {
      els.txAmount.value = '650.00';
      els.txCategory.value = 'groceries';
      els.txHour.value = '13.5';
      els.txMerchantRisk.value = '0.10';
      els.txDistance.value = '2.5';
      els.txVelocity.value = '1';
      els.txDeviceMismatch.checked = false;
      els.txIntl.checked = false;
    } else if (preset === 'travel') {
      els.txAmount.value = '28500.00';
      els.txCategory.value = 'electronics';
      els.txHour.value = '22';
      els.txMerchantRisk.value = '0.42';
      els.txDistance.value = '140';
      els.txVelocity.value = '5';
      els.txDeviceMismatch.checked = false;
      els.txIntl.checked = true;
    } else if (preset === 'fraud') {
      els.txAmount.value = '185000.00';
      els.txCategory.value = 'crypto_exchange';
      els.txHour.value = '3';
      els.txMerchantRisk.value = '0.92';
      els.txDistance.value = '1850';
      els.txVelocity.value = '9';
      els.txDeviceMismatch.checked = true;
      els.txIntl.checked = true;
    } else if (preset === 'lakh50') {
      els.txAmount.value = '5250000.00';
      els.txCategory.value = 'crypto_exchange';
      els.txHour.value = '2.5';
      els.txMerchantRisk.value = '0.88';
      els.txDistance.value = '2100';
      els.txVelocity.value = '6';
      els.txDeviceMismatch.checked = true;
      els.txIntl.checked = true;
    }
    updateAmountReadout();
    switchView('scorer');
    runScore();
  }

  // Navigation Pills
  els.navPills.forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.nav));
  });

  // CSV Dropzone & Paste Actions
  els.csvDropzone.addEventListener('click', () => els.csvFileInput.click());
  els.csvDropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.csvFileInput.click();
    }
  });
  els.csvDropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.csvDropzone.classList.add('is-drag');
  });
  els.csvDropzone.addEventListener('dragleave', () => els.csvDropzone.classList.remove('is-drag'));
  els.csvDropzone.addEventListener('drop', async (e) => {
    e.preventDefault();
    els.csvDropzone.classList.remove('is-drag');
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    const text = await file.text();
    els.csvPasteInput.value = text.slice(0, 12000);
    await analyzeCsv(text, file.name);
  });
  els.csvFileInput.addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    els.csvPasteInput.value = text.slice(0, 12000);
    await analyzeCsv(text, file.name);
  });

  els.sampleCsvBtn.addEventListener('click', () => loadSampleCsv(false));
  els.downloadSampleBtn.addEventListener('click', () => loadSampleCsv(true));
  els.analyzeCsvBtn.addEventListener('click', () => analyzeCsv(els.csvPasteInput.value, 'pasted_ledger.csv'));
  els.exportCsvBtn.addEventListener('click', exportAnnotatedCsv);

  // Ledger Filtering & Expandable Rows
  function setLedgerFilter(filterName, activeBtn) {
    state.ledgerFilter = filterName;
    state.visibleLimit = PAGE_STEP;
    [els.filterAllBtn, els.filterFlaggedBtn, els.filterHighvalBtn].forEach((b) =>
      b.classList.toggle('active', b === activeBtn)
    );
    renderLedgerRows();
  }

  els.filterAllBtn.addEventListener('click', () => setLedgerFilter('all', els.filterAllBtn));
  els.filterFlaggedBtn.addEventListener('click', () => setLedgerFilter('flagged', els.filterFlaggedBtn));
  els.filterHighvalBtn.addEventListener('click', () => setLedgerFilter('highval', els.filterHighvalBtn));
  els.ledgerSearch.addEventListener('input', (e) => {
    state.searchQuery = e.target.value || '';
    state.visibleLimit = PAGE_STEP;
    renderLedgerRows();
  });
  els.ledgerLoadMore.addEventListener('click', () => {
    state.visibleLimit += PAGE_STEP;
    renderLedgerRows();
  });
  els.ledgerRows.addEventListener('click', (e) => {
    const btn = e.target.closest('.ledger-row-btn');
    if (!btn) return;
    const rowNum = Number(btn.dataset.rowNum);
    state.expandedRowNum = state.expandedRowNum === rowNum ? null : rowNum;
    renderLedgerRows();
  });

  // Synthetic & Scoring Controls
  els.retrainBtn.addEventListener('click', runTrain);
  els.trainSynBtn.addEventListener('click', runTrain);
  els.scoreForm.addEventListener('submit', runScore);
  els.txAmount.addEventListener('input', updateAmountReadout);
  els.presetNormalBtn.addEventListener('click', () => applyPreset('normal'));
  els.presetTravelBtn.addEventListener('click', () => applyPreset('travel'));
  els.presetFraudBtn.addEventListener('click', () => applyPreset('fraud'));
  els.presetLakh50Btn.addEventListener('click', () => applyPreset('lakh50'));

  els.amountChips.addEventListener('click', (e) => {
    const chip = e.target.closest('[data-amt]');
    if (!chip) return;
    els.txAmount.value = chip.dataset.amt;
    updateAmountReadout();
    runScore();
  });

  els.thresholdSlider.addEventListener('input', (e) => {
    els.thresholdValue.textContent = Number(e.target.value).toFixed(2);
    state.threshold = Number(e.target.value);
    renderLedgerRows();
    updateThresholdImpact();
  });
  els.thresholdSlider.addEventListener('change', (e) => updateThreshold(e.target.value));
  els.useOptimalBtn.addEventListener('click', () => updateThreshold(state.aeOptimalThreshold));

  els.cmModelTabs.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-model]');
    if (!btn) return;
    state.selectedCmModel = btn.dataset.model;
    els.cmModelTabs.querySelectorAll('.pill-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    renderConfusionMatrix();
  });

  // Interactive Loss Curve Hover Tooltip
  els.lossSvg.addEventListener('mousemove', (e) => {
    const hit = e.target.closest('.loss-hit');
    if (!hit) {
      els.lossTooltip.hidden = true;
      return;
    }
    els.lossTooltip.textContent = `Epoch ${hit.dataset.epoch}: MSE ${hit.dataset.loss}`;
    els.lossTooltip.hidden = false;
  });
  els.lossSvg.addEventListener('mouseleave', () => {
    els.lossTooltip.hidden = true;
  });

  updateAmountReadout();
  runTrain();
})();
