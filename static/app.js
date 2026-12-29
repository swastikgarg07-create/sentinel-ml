(() => {
  'use strict';

  const state = {
    benchmark: null,
    csvResult: null,
    selectedCmModel: 'pytorch_ae',
    aeOptimalThreshold: 0.5,
    threshold: 0.5,
    activeView: 'ledger',
    ledgerFilter: 'all',
    searchQuery: '',
    lastCsvPayload: null,
  };

  const els = {
    statusDot: document.getElementById('status-dot'),
    engineStatus: document.getElementById('engine-status'),
    csvBadge: document.getElementById('csv-badge'),
    exportCsvBtn: document.getElementById('export-csv-btn'),
    retrainBtn: document.getElementById('retrain-btn'),
    panelTabs: document.querySelectorAll('[data-panel-tab]'),
    panels: document.querySelectorAll('[data-panel]'),
    srcTabs: document.querySelectorAll('[data-src-tab]'),
    tabCsv: document.getElementById('tab-csv'),
    tabSynthetic: document.getElementById('tab-synthetic'),
    viewTabs: document.querySelectorAll('[data-view]'),
    viewLedger: document.getElementById('view-ledger'),
    viewScorer: document.getElementById('view-scorer'),
    stageHeading: document.getElementById('stage-heading'),
    stageSubtitle: document.getElementById('stage-subtitle'),
    csvDropzone: document.getElementById('csv-dropzone'),
    csvFileInput: document.getElementById('csv-file-input'),
    sampleCsvBtn: document.getElementById('sample-csv-btn'),
    downloadSampleBtn: document.getElementById('download-sample-btn'),
    csvContamination: document.getElementById('csv-contamination'),
    csvEpochs: document.getElementById('csv-epochs'),
    csvPasteInput: document.getElementById('csv-paste-input'),
    analyzeCsvBtn: document.getElementById('analyze-csv-btn'),
    csvColChips: document.getElementById('csv-col-chips'),
    cfgSamples: document.getElementById('cfg-samples'),
    cfgFraudRate: document.getElementById('cfg-fraud-rate'),
    cfgEpochs: document.getElementById('cfg-epochs'),
    cfgSeed: document.getElementById('cfg-seed'),
    trainSynBtn: document.getElementById('train-syn-btn'),
    statSplit: document.getElementById('stat-split'),
    statFraudRate: document.getElementById('stat-fraud-rate'),
    statFeatures: document.getElementById('stat-features'),
    statWinner: document.getElementById('stat-winner'),
    thresholdSlider: document.getElementById('threshold-slider'),
    thresholdValue: document.getElementById('threshold-value'),
    useOptimalBtn: document.getElementById('use-optimal-btn'),
    csvRowCount: document.getElementById('csv-row-count'),
    csvFlaggedCount: document.getElementById('csv-flagged-count'),
    csvFlaggedPct: document.getElementById('csv-flagged-pct'),
    csvMaxScore: document.getElementById('csv-max-score'),
    filterAllBtn: document.getElementById('filter-all-btn'),
    filterFlaggedBtn: document.getElementById('filter-flagged-btn'),
    ledgerSearch: document.getElementById('ledger-search'),
    ledgerRows: document.getElementById('ledger-rows'),
    presetNormalBtn: document.getElementById('preset-normal-btn'),
    presetTravelBtn: document.getElementById('preset-travel-btn'),
    presetFraudBtn: document.getElementById('preset-fraud-btn'),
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
    cmModelTabs: document.getElementById('cm-model-tabs'),
    cmTn: document.getElementById('cm-tn'),
    cmFp: document.getElementById('cm-fp'),
    cmFn: document.getElementById('cm-fn'),
    cmTp: document.getElementById('cm-tp'),
    cmRates: document.getElementById('cm-rates'),
  };

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function setStatus(text, mode = 'busy') {
    els.engineStatus.textContent = text;
    els.statusDot.className = 'status-dot' + (mode === 'ready' ? ' ready' : mode === 'error' ? ' error' : '');
  }

  function switchView(view) {
    state.activeView = view;
    els.viewTabs.forEach((b) => b.classList.toggle('active', b.dataset.view === view));
    els.viewLedger.hidden = view !== 'ledger';
    els.viewScorer.hidden = view !== 'scorer';
    if (view === 'ledger') {
      els.stageHeading.textContent = state.csvResult ? state.csvResult.filename : 'Account & Balance Sheet Scanner';
      els.stageSubtitle.textContent = 'IsolationForest + PyTorch Autoencoder Reconstruction';
    } else {
      els.stageHeading.textContent = 'Live Transaction Scorer';
      els.stageSubtitle.textContent = 'Test single transactions across Scikit-learn and PyTorch';
    }
  }

  function renderLossCurve(training) {
    const history = training?.loss_history || [];
    if (!history.length) return;

    const w = 360;
    const h = 150;
    const padX = 14;
    const padY = 14;
    const minLoss = Math.min(...history);
    const maxLoss = Math.max(...history);
    const span = Math.max(maxLoss - minLoss, 1e-6);

    const pts = history.map((val, idx) => {
      const x = padX + (idx / Math.max(history.length - 1, 1)) * (w - padX * 2);
      const y = h - padY - ((val - minLoss) / span) * (h - padY * 2);
      return [x, y];
    });

    const linePoints = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
    const areaPath =
      `M ${pts[0][0].toFixed(1)},${h - padY} ` +
      pts.map(([x, y]) => `L ${x.toFixed(1)},${y.toFixed(1)}`).join(' ') +
      ` L ${pts[pts.length - 1][0].toFixed(1)},${h - padY} Z`;

    els.lossSvg.innerHTML = `
      <defs>
        <linearGradient id="lossGrad" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stop-color="#bf5af2" stop-opacity="0.35"/>
          <stop offset="100%" stop-color="#bf5af2" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      <line x1="${padX}" y1="${h / 2}" x2="${w - padX}" y2="${h / 2}" stroke="rgba(255,255,255,0.06)" stroke-dasharray="4 4"/>
      <path d="${areaPath}" fill="url(#lossGrad)"/>
      <polyline points="${linePoints}" fill="none" stroke="#bf5af2" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="${pts[0][0].toFixed(1)}" cy="${pts[0][1].toFixed(1)}" r="3" fill="#ffd60a"/>
      <circle cx="${pts[pts.length - 1][0].toFixed(1)}" cy="${pts[pts.length - 1][1].toFixed(1)}" r="3.5" fill="#30d158"/>
    `;

    els.lossSummary.textContent = `${training.initial_loss.toFixed(3)} -> ${training.final_loss.toFixed(3)}`;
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
      `${model.name} · Prec ${(model.precision * 100).toFixed(1)}% · Rec ${(model.recall * 100).toFixed(1)}% · F1 ${model.f1.toFixed(3)}`;
  }

  function renderCsvResults(data) {
    state.csvResult = data;
    els.exportCsvBtn.disabled = false;
    els.csvBadge.textContent = `${data.summary.flagged_count} flagged / ${data.row_count} rows`;

    els.csvRowCount.textContent = data.row_count.toLocaleString();
    els.csvFlaggedCount.textContent = data.summary.flagged_count.toLocaleString();
    els.csvFlaggedPct.textContent = `${data.summary.flagged_pct}%`;
    els.csvMaxScore.textContent = `${(data.summary.max_score * 100).toFixed(1)}%`;

    const cols = data.detected_columns;
    const chips = [
      ...cols.numeric.map((c) => `<span class="col-chip mono">num: ${esc(c)}</span>`),
      ...cols.date.map((c) => `<span class="col-chip mono">date: ${esc(c)}</span>`),
      ...cols.categorical.map((c) => `<span class="col-chip mono">cat: ${esc(c)}</span>`),
      ...cols.text.map((c) => `<span class="col-chip mono">txt: ${esc(c)}</span>`),
    ];
    els.csvColChips.innerHTML = chips.join('');

    renderLossCurve(data.pytorch_training);
    renderLedgerRows();
    if (state.activeView === 'ledger') {
      els.stageHeading.textContent = data.filename;
    }
  }

  function renderLedgerRows() {
    if (!state.csvResult) return;
    const q = state.searchQuery.trim().toLowerCase();
    const thresh = state.threshold;

    const visible = state.csvResult.rows.filter((r) => {
      const isFlagged = r.ensemble_score >= thresh || r.torch_score >= thresh;
      if (state.ledgerFilter === 'flagged' && !isFlagged) return false;
      if (!q) return true;
      const hay = (JSON.stringify(r.raw) + ' ' + r.reasons.join(' ')).toLowerCase();
      return hay.includes(q);
    });

    const flaggedDynamic = state.csvResult.rows.filter((r) => r.ensemble_score >= thresh || r.torch_score >= thresh).length;
    els.csvFlaggedCount.textContent = flaggedDynamic.toLocaleString();
    els.csvFlaggedPct.textContent = `${((flaggedDynamic / Math.max(1, state.csvResult.row_count)) * 100).toFixed(1)}%`;
    els.csvBadge.textContent = `${flaggedDynamic} flagged / ${state.csvResult.row_count} rows`;

    if (!visible.length) {
      els.ledgerRows.innerHTML = '<div class="empty-state">No rows match the current threshold or search filter.</div>';
      return;
    }

    els.ledgerRows.innerHTML = visible
      .slice(0, 120)
      .map((r) => {
        const isFlagged = r.ensemble_score >= thresh || r.torch_score >= thresh;
        const fieldsHtml = Object.entries(r.raw)
          .slice(0, 6)
          .map(([k, v]) => `<span><strong>${esc(k)}</strong>${esc(v || '—')}</span>`)
          .join('');
        const reasonsHtml = r.reasons.length
          ? `<div class="ledger-reasons">Drivers: ${r.reasons.map(esc).join(' · ')}</div>`
          : '';
        return `
          <div class="ledger-row ${isFlagged ? 'is-flagged' : ''}">
            <div class="ledger-top">
              <div class="ledger-meta">
                <span class="risk-tag ${isFlagged ? 'flagged' : 'normal'}">${isFlagged ? 'FLAGGED ANOMALY' : 'NORMAL'}</span>
                <span class="mono">Row #${r.row_num}</span>
              </div>
              <div class="ledger-meta mono">
                <span>Risk ${(r.ensemble_score * 100).toFixed(1)}%</span>
                <span>Iso ${(r.iso_score * 100).toFixed(0)}%</span>
                <span>AE ${(r.torch_score * 100).toFixed(0)}% (MSE ${r.raw_mse.toFixed(3)})</span>
              </div>
            </div>
            <div class="ledger-fields">${fieldsHtml}</div>
            ${reasonsHtml}
          </div>
        `;
      })
      .join('');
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
    const headers = [...state.csvResult.detected_columns.headers, 'ensemble_score', 'isoforest_score', 'pytorch_ae_score', 'pytorch_raw_mse', 'flagged', 'drivers'];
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
        ].map(escCsv).join(',')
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

      els.scoreVerdictBadge.textContent = data.verdict.replace('_', ' ');
      els.scoreVerdictBadge.className = 'verdict-badge ' + (
        data.verdict === 'HIGH_RISK' ? 'high' : data.verdict === 'ELEVATED_ANOMALY' ? 'elevated' : 'normal'
      );
      els.scoreEnsemble.textContent = `Ensemble: ${(data.ensemble_score * 100).toFixed(1)}% (${data.votes_flagged}/3 flagged)`;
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
    }
    switchView('scorer');
    runScore();
  }

  // Tab & Panel Switchers
  els.panelTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.panelTab;
      els.panelTabs.forEach((b) => b.classList.toggle('active', b === btn));
      els.panels.forEach((p) => p.classList.toggle('is-mobile-active', p.dataset.panel === target));
    });
  });

  els.srcTabs.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.srcTab;
      els.srcTabs.forEach((b) => b.classList.toggle('active', b === btn));
      els.tabCsv.hidden = target !== 'csv';
      els.tabSynthetic.hidden = target !== 'synthetic';
    });
  });

  els.viewTabs.forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });

  // CSV Dropzone & Paste Actions
  els.csvDropzone.addEventListener('click', () => els.csvFileInput.click());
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

  els.filterAllBtn.addEventListener('click', () => {
    state.ledgerFilter = 'all';
    els.filterAllBtn.classList.add('active');
    els.filterFlaggedBtn.classList.remove('active');
    renderLedgerRows();
  });
  els.filterFlaggedBtn.addEventListener('click', () => {
    state.ledgerFilter = 'flagged';
    els.filterFlaggedBtn.classList.add('active');
    els.filterAllBtn.classList.remove('active');
    renderLedgerRows();
  });
  els.ledgerSearch.addEventListener('input', (e) => {
    state.searchQuery = e.target.value || '';
    renderLedgerRows();
  });

  // Synthetic & Scoring Controls
  els.retrainBtn.addEventListener('click', runTrain);
  els.trainSynBtn.addEventListener('click', runTrain);
  els.scoreForm.addEventListener('submit', runScore);
  els.presetNormalBtn.addEventListener('click', () => applyPreset('normal'));
  els.presetTravelBtn.addEventListener('click', () => applyPreset('travel'));
  els.presetFraudBtn.addEventListener('click', () => applyPreset('fraud'));

  els.thresholdSlider.addEventListener('input', (e) => {
    els.thresholdValue.textContent = Number(e.target.value).toFixed(2);
    state.threshold = Number(e.target.value);
    renderLedgerRows();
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

  runTrain();
})();
