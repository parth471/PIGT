/**
 * PIGT Dashboard — app.js
 * Bay of Bengal Ocean Forecasting Application
 * Person 3: Feature Engineering, Classification, Recommendation, and Dashboard UI
 */

(function () {
  'use strict';

  // --- Global State ---
  let dashboardData = null;
  let activeSection = 'overview';
  let selectedSampleIdx = 0;
  let selectedMapLayer = 'class';
  let selectedTsVar = 'sst';
  let charts = {};

  // Class definitions & colors
  const CLASS_CONFIG = [
    { name: 'CALM', color: '#22c55e', bg: 'rgba(34,197,94,0.15)', border: 'rgba(34,197,94,0.3)' },
    { name: 'MODERATE', color: '#3b82f6', bg: 'rgba(59,130,246,0.15)', border: 'rgba(59,130,246,0.3)' },
    { name: 'ROUGH_SEAS', color: '#f59e0b', bg: 'rgba(245,158,11,0.15)', border: 'rgba(245,158,11,0.3)' },
    { name: 'HEAT_STRESS', color: '#ef4444', bg: 'rgba(239,68,68,0.15)', border: 'rgba(239,68,68,0.3)' },
    { name: 'STORM', color: '#7c3aed', bg: 'rgba(124,58,237,0.15)', border: 'rgba(124,58,237,0.3)' },
  ];

  const TIER_CONFIG = {
    GREEN: { color: '#22c55e', label: 'GREEN' },
    AMBER: { color: '#f59e0b', label: 'AMBER' },
    RED: { color: '#ef4444', label: 'RED' },
    BLACK: { color: '#111827', label: 'BLACK' },
  };

  const VAR_TITLES = {
    sst: 'Sea Surface Temp',
    salinity: 'Salinity',
    u_current: 'Zonal Current (U)',
    v_current: 'Meridional Current (V)',
    swh: 'Significant Wave Ht',
    wind_speed: 'Wind Speed',
    wind_direction: 'Wind Direction',
    pressure: 'Surface Pressure',
  };

  // --- Initializer ---
  async function init() {
    try {
      const resp = await fetch('dashboard_data.json');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      dashboardData = await resp.json();
      console.log('Loaded dashboard data:', dashboardData);

      document.getElementById('status-text').textContent = 'Online — 12,204 Nodes';
      setupNavigation();
      setupSampleSelector();
      setupTimeSeriesSelector();
      setupMapControls();
      renderAll();
    } catch (err) {
      console.error('Failed to load dashboard data:', err);
      document.getElementById('status-text').textContent = 'Error loading data';
    }
  }

  // --- Navigation & Sidebar ---
  function setupNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach((btn) => {
      btn.addEventListener('click', () => {
        const sec = btn.dataset.section;
        if (!sec) return;
        navItems.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');

        document.querySelectorAll('.section').forEach((s) => s.classList.remove('active'));
        const targetSec = document.getElementById(`section-${sec}`);
        if (targetSec) targetSec.classList.add('active');

        activeSection = sec;
        const breadcrumb = document.getElementById('breadcrumb');
        if (breadcrumb) breadcrumb.textContent = btn.querySelector('span:last-child').textContent;

        // Trigger chart resizes/canvas draw when switching tabs
        setTimeout(() => {
          Object.values(charts).forEach((c) => c && c.resize && c.resize());
          if (sec === 'map') drawMap();
        }, 100);
      });
    });

    const toggle = document.getElementById('sidebar-toggle');
    const sidebar = document.getElementById('sidebar');
    const main = document.getElementById('main');
    if (toggle && sidebar && main) {
      toggle.addEventListener('click', () => {
        sidebar.classList.toggle('collapsed');
        main.classList.toggle('full');
        setTimeout(() => {
          Object.values(charts).forEach((c) => c && c.resize && c.resize());
          if (activeSection === 'map') drawMap();
        }, 320);
      });
    }
  }

  // --- Sample Selector ---
  function setupSampleSelector() {
    const select = document.getElementById('sample-select');
    if (!select || !dashboardData.predictions_samples) return;

    select.innerHTML = '';
    dashboardData.predictions_samples.forEach((sample, idx) => {
      const opt = document.createElement('option');
      opt.value = idx;
      opt.textContent = `T+1: ${sample.date} (Seq #${idx + 1})`;
      select.appendChild(opt);
    });

    select.value = selectedSampleIdx;
    select.addEventListener('change', (e) => {
      selectedSampleIdx = parseInt(e.target.value, 10);
      updateSampleViews();
    });
  }

  // --- Time-series Selector ---
  function setupTimeSeriesSelector() {
    const select = document.getElementById('ts-var-select');
    if (!select || !dashboardData.meta || !dashboardData.meta.target_order) return;

    select.innerHTML = '';
    dashboardData.meta.target_order.forEach((varName) => {
      const opt = document.createElement('option');
      opt.value = varName;
      opt.textContent = `${VAR_TITLES[varName] || varName} (${dashboardData.predictions_samples[0]?.variables[varName]?.units || ''})`;
      select.appendChild(opt);
    });

    select.value = selectedTsVar;
    select.addEventListener('change', (e) => {
      selectedTsVar = e.target.value;
      renderForecastTimeSeriesChart();
    });
  }

  // --- Map Controls ---
  function setupMapControls() {
    const select = document.getElementById('map-layer-select');
    if (select) {
      select.addEventListener('change', (e) => {
        selectedMapLayer = e.target.value;
        updateMapLegend();
        drawMap();
      });
    }

    const canvas = document.getElementById('map-canvas');
    if (canvas) {
      window.addEventListener('resize', () => {
        if (activeSection === 'map') drawMap();
      });
    }
  }

  // --- Render Everything ---
  function renderAll() {
    renderOverviewKPIs();
    renderOverviewCharts();
    renderForecastCards();
    renderForecastTimeSeriesChart();
    updateMapLegend();
    drawMap();
    renderClassificationTab();
    renderRecommendationsTab();
    renderModelMetricsTab();
    renderExplainabilityTab();
  }

  function updateSampleViews() {
    renderForecastCards();
    drawMap();
    renderClassificationSampleChart();
    renderRecommendationsTab();
  }

  // ============================================================
  // 1. OVERVIEW TAB
  // ============================================================
  function renderOverviewKPIs() {
    if (!dashboardData) return;
    const nNodes = document.querySelector('#kpi-nodes .kpi-value');
    if (nNodes) nNodes.textContent = (dashboardData.meta.n_nodes || 12204).toLocaleString();

    const badge = document.querySelector('.preliminary-badge');
    if (badge && dashboardData.meta.model_label) {
      badge.textContent = dashboardData.meta.model_label.toUpperCase();
      if (!dashboardData.meta.is_demo) {
        badge.style.background = 'rgba(16, 185, 129, 0.16)';
        badge.style.color = '#34d399';
        badge.style.borderColor = 'rgba(16, 185, 129, 0.35)';
      }
    }

    const kpiVal = document.querySelector('#kpi-overall-mae .kpi-value');
    const kpiLbl = document.querySelector('#kpi-overall-mae .kpi-label');
    if (kpiVal && kpiLbl && dashboardData.meta.sst_r2 !== undefined && dashboardData.meta.sst_r2 !== null) {
      kpiVal.textContent = dashboardData.meta.sst_r2.toFixed(4);
      kpiLbl.textContent = `SST R² (${dashboardData.meta.model_label || 'Test'})`;
    }
  }

  function renderOverviewCharts() {
    // Chart 1: Per-Target MAE (RAPID5)
    const ctxMae = document.getElementById('chart-mae-overview');
    if (ctxMae && dashboardData.rapid5_metrics) {
      const targets = dashboardData.meta.target_order || Object.keys(dashboardData.rapid5_metrics);
      const labels = targets.map((t) => VAR_TITLES[t] || t);
      const values = targets.map((t) => {
        const m = dashboardData.rapid5_metrics[t];
        return m.mae !== undefined ? m.mae : (m.circular_mae !== undefined ? m.circular_mae : 0);
      });

      if (charts.maeOverview) charts.maeOverview.destroy();
      charts.maeOverview = new Chart(ctxMae, {
        type: 'bar',
        data: {
          labels,
          datasets: [{
            label: 'MAE (Physical Units)',
            data: values,
            backgroundColor: 'rgba(6, 182, 212, 0.65)',
            borderColor: '#06b6d4',
            borderWidth: 1.5,
            borderRadius: 6,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: (ctx) => {
                  const t = targets[ctx.dataIndex];
                  const unit = dashboardData.rapid5_metrics[t]?.units || '';
                  return ` MAE: ${ctx.parsed.y} ${unit}`;
                }
              }
            }
          },
          scales: {
            x: {
              grid: { color: 'rgba(255,255,255,0.04)' },
              ticks: { color: '#94a3b8', font: { size: 11 } }
            },
            y: {
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { color: '#94a3b8' }
            }
          }
        }
      });
    }

    // Chart 2: Dataset Split Doughnut
    const ctxSplit = document.getElementById('chart-split');
    if (ctxSplit) {
      if (charts.split) charts.split.destroy();
      charts.split = new Chart(ctxSplit, {
        type: 'doughnut',
        data: {
          labels: ['Train (549 seqs)', 'Validation (118 seqs)', 'Test (118 seqs)'],
          datasets: [{
            data: [549, 118, 118],
            backgroundColor: ['#06b6d4', '#818cf8', '#f59e0b'],
            borderColor: '#0a0f1e',
            borderWidth: 3,
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: {
              position: 'bottom',
              labels: { color: '#94a3b8', boxWidth: 12, padding: 10, font: { size: 11 } }
            }
          },
          cutout: '68%'
        }
      });
    }
  }

  // ============================================================
  // 2. FORECAST TAB
  // ============================================================
  function renderForecastCards() {
    const wrap = document.getElementById('forecast-cards');
    if (!wrap || !dashboardData.predictions_samples) return;

    const currentSample = dashboardData.predictions_samples[selectedSampleIdx];
    if (!currentSample || !currentSample.variables) return;

    wrap.innerHTML = '';
    const targets = dashboardData.meta.target_order || Object.keys(currentSample.variables);

    targets.forEach((varName) => {
      const v = currentSample.variables[varName];
      if (!v) return;

      const card = document.createElement('div');
      card.className = 'fcast-card';

      let errClass = 'err-good';
      if (v.error > 1.5 && varName !== 'wind_direction' && varName !== 'pressure') errClass = 'err-bad';
      else if (v.error > 0.5 && varName !== 'wind_direction') errClass = 'err-ok';

      card.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div class="fcast-var">${VAR_TITLES[varName] || varName}</div>
          <span style="font-size:10px;color:var(--text-dim);font-family:'JetBrains Mono',monospace;">${varName.toUpperCase()}</span>
        </div>
        <div class="fcast-pred">${v.predicted} <span class="fcast-unit">${v.units}</span></div>
        <div class="fcast-error-row">
          <span class="fcast-obs">Obs: ${v.observed} ${v.units}</span>
          <span class="fcast-err ${errClass}">Δ ${v.error}</span>
        </div>
      `;
      wrap.appendChild(card);
    });
  }

  function renderForecastTimeSeriesChart() {
    const ctx = document.getElementById('chart-ts');
    if (!ctx || !dashboardData.predictions_samples) return;

    const samples = dashboardData.predictions_samples;
    const labels = samples.map((s, idx) => `T+${idx + 1}`);
    const predVals = samples.map((s) => s.variables[selectedTsVar]?.predicted ?? null);
    const obsVals = samples.map((s) => s.variables[selectedTsVar]?.observed ?? null);
    const unit = samples[0]?.variables[selectedTsVar]?.units || '';

    if (charts.ts) charts.ts.destroy();
    charts.ts = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: `PIGT Predicted (${unit})`,
            data: predVals,
            borderColor: '#22d3ee',
            backgroundColor: 'rgba(34, 211, 238, 0.12)',
            fill: true,
            borderWidth: 2.5,
            tension: 0.35,
            pointRadius: 3,
            pointHoverRadius: 6,
          },
          {
            label: `Observed Truth (${unit})`,
            data: obsVals,
            borderColor: '#a5b4fc',
            borderWidth: 2,
            borderDash: [5, 4],
            tension: 0.35,
            pointRadius: 2,
            pointHoverRadius: 5,
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            position: 'top',
            labels: { color: '#f1f5f9', font: { size: 12 } }
          },
          tooltip: {
            callbacks: {
              title: (ctx) => `Sample ${ctx[0].label}: ${samples[ctx[0].dataIndex]?.date || ''}`,
              afterBody: (ctx) => {
                const p = ctx[0]?.parsed?.y;
                const o = ctx[1]?.parsed?.y;
                if (p !== undefined && o !== undefined) {
                  return `Error: ${Math.abs(p - o).toFixed(3)} ${unit}`;
                }
                return '';
              }
            }
          }
        },
        scales: {
          x: {
            grid: { color: 'rgba(255,255,255,0.04)' },
            ticks: { color: '#94a3b8' }
          },
          y: {
            grid: { color: 'rgba(255,255,255,0.06)' },
            ticks: { color: '#94a3b8' }
          }
        }
      }
    });
  }

  // ============================================================
  // 3. MAP TAB
  // ============================================================
  function updateMapLegend() {
    const legend = document.getElementById('map-legend');
    if (!legend) return;

    legend.innerHTML = '';
    if (selectedMapLayer === 'class') {
      CLASS_CONFIG.forEach((c) => {
        const item = document.createElement('div');
        item.className = 'legend-item';
        item.innerHTML = `<span class="legend-dot" style="background:${c.color}"></span><span>${c.name}</span>`;
        legend.appendChild(item);
      });
    } else {
      const gradientColors = [
        { label: 'Low', color: '#38bdf8' },
        { label: 'Mid', color: '#f59e0b' },
        { label: 'High', color: '#ef4444' },
      ];
      gradientColors.forEach((g) => {
        const item = document.createElement('div');
        item.className = 'legend-item';
        item.innerHTML = `<span class="legend-dot" style="background:${g.color}"></span><span>${g.label}</span>`;
        legend.appendChild(item);
      });
    }
  }

  function drawMap() {
    const canvas = document.getElementById('map-canvas');
    if (!canvas || !dashboardData.node_coords) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // High-DPI crisp rendering
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const width = rect.width || 900;
    const height = 520;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Background gradient: deep ocean styling
    const bgGrad = ctx.createLinearGradient(0, 0, width, height);
    bgGrad.addColorStop(0, '#060d1f');
    bgGrad.addColorStop(0.5, '#0b1633');
    bgGrad.addColorStop(1, '#050a17');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    // Lat / Lon bounds for Bay of Bengal
    const latMin = 10.0, latMax = 20.0;
    const lonMin = 80.0, lonMax = 90.0;
    const pad = 45;

    function toScreen(lat, lon) {
      const x = pad + ((lon - lonMin) / (lonMax - lonMin)) * (width - 2 * pad);
      const y = height - pad - ((lat - latMin) / (latMax - latMin)) * (height - 2 * pad);
      return [x, y];
    }

    // Grid lines & labels
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748b';
    ctx.font = '10px JetBrains Mono, monospace';

    for (let lat = 10; lat <= 20; lat += 2) {
      const [x1, y1] = toScreen(lat, lonMin);
      const [x2, y2] = toScreen(lat, lonMax);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.fillText(`${lat}°N`, 10, y1 + 3);
    }

    for (let lon = 80; lon <= 90; lon += 2) {
      const [x1, y1] = toScreen(latMin, lon);
      const [x2, y2] = toScreen(latMax, lon);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.fillText(`${lon}°E`, x1 - 10, height - 12);
    }

    // Bathymetry / Coastline silhouette indicators
    ctx.save();
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.25)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    // Simplified coastal shelf curve
    ctx.beginPath();
    const coastPoints = [
      [10, 80], [13, 80.3], [16, 82], [18, 84], [19.5, 86], [20, 89]
    ];
    coastPoints.forEach(([lat, lon], i) => {
      const [x, y] = toScreen(lat, lon);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // Node plotting
    const nodeLats = dashboardData.node_coords.lat;
    const nodeLons = dashboardData.node_coords.lon;
    const sampleDist = dashboardData.class_dist_samples?.[selectedSampleIdx];
    const nodeLabels = sampleDist?.node_labels || [];
    const stride = 5; // matches dashboard_export thinned stride
    const nThinned = nodeLabels.length > 0 ? nodeLabels.length : Math.floor(nodeLats.length / stride);

    let classCounts = [0, 0, 0, 0, 0];

    for (let i = 0; i < nThinned; i++) {
      const origIdx = i * stride;
      if (origIdx >= nodeLats.length) break;

      const lat = nodeLats[origIdx];
      const lon = nodeLons[origIdx];
      const [sx, sy] = toScreen(lat, lon);

      let color = '#3b82f6';
      const label = nodeLabels[i] !== undefined ? nodeLabels[i] : 1;
      if (label >= 0 && label < 5) classCounts[label]++;

      if (selectedMapLayer === 'class') {
        color = CLASS_CONFIG[label]?.color || '#3b82f6';
      } else if (selectedMapLayer === 'storm_index') {
        const val = sampleDist?.storm_index?.[i];
        const stormScore = val !== undefined ? val : ((sampleDist?.node_proba?.[i]?.[4] || 0) * 3.0 + (sampleDist?.node_proba?.[i]?.[2] || 0) * 1.5);
        color = stormScore >= 1.5 ? '#ef4444' : (stormScore >= 0.8 ? '#f59e0b' : '#38bdf8');
      } else if (selectedMapLayer === 'sst_anomaly') {
        const val = sampleDist?.sst_anomaly?.[i] ?? 0;
        color = val >= 1.0 ? '#ef4444' : (val >= 0.3 ? '#fbbf24' : (val <= -0.5 ? '#60a5fa' : '#38bdf8'));
      } else if (selectedMapLayer === 'swh') {
        const val = sampleDist?.swh?.[i] ?? 1.0;
        color = val >= 2.5 ? '#ef4444' : (val >= 1.5 ? '#f59e0b' : '#22c55e');
      } else if (selectedMapLayer === 'wind_speed') {
        const val = sampleDist?.wind_speed?.[i] ?? 5.0;
        color = val >= 12.0 ? '#ef4444' : (val >= 7.0 ? '#a78bfa' : '#38bdf8');
      }

      ctx.beginPath();
      ctx.arc(sx, sy, 2.8, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }

    // Map Title badge on canvas
    ctx.fillStyle = 'rgba(10, 15, 30, 0.75)';
    ctx.fillRect(pad + 10, pad + 10, 240, 50);
    ctx.strokeStyle = 'rgba(255,255,255,0.1)';
    ctx.strokeRect(pad + 10, pad + 10, 240, 50);

    ctx.fillStyle = '#f1f5f9';
    ctx.font = 'bold 12px Inter, sans-serif';
    ctx.fillText('Bay of Bengal (10°-20°N, 80°-90°E)', pad + 20, pad + 28);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText(`Date: ${dashboardData.predictions_samples[selectedSampleIdx]?.date || ''} · Sample #${selectedSampleIdx + 1}`, pad + 20, pad + 46);

    // Update Map Stats under canvas
    const statsWrap = document.getElementById('map-stats');
    if (statsWrap) {
      const totalSampled = nThinned || 1;
      statsWrap.innerHTML = `
        <div class="map-stat">
          <div class="map-stat-label">Active Layer</div>
          <div class="map-stat-val">${selectedMapLayer.toUpperCase()}</div>
        </div>
        <div class="map-stat">
          <div class="map-stat-label">Rendered Grid Points</div>
          <div class="map-stat-val">${nThinned.toLocaleString()} / 12,204</div>
        </div>
        <div class="map-stat">
          <div class="map-stat-label">Calm / Moderate</div>
          <div class="map-stat-val" style="color:#22c55e">${(((classCounts[0] + classCounts[1]) / totalSampled) * 100).toFixed(1)}%</div>
        </div>
        <div class="map-stat">
          <div class="map-stat-label">Rough Seas</div>
          <div class="map-stat-val" style="color:#f59e0b">${((classCounts[2] / totalSampled) * 100).toFixed(1)}%</div>
        </div>
        <div class="map-stat">
          <div class="map-stat-label">Storm Alerts</div>
          <div class="map-stat-val" style="color:#7c3aed">${((classCounts[4] / totalSampled) * 100).toFixed(2)}%</div>
        </div>
      `;
    }
  }

  // ============================================================
  // 4. CLASSIFICATION TAB
  // ============================================================
  function renderClassificationTab() {
    renderClassificationSampleChart();
    renderConfusionMatrix();
    renderPerClassMetrics();
  }

  function renderClassificationSampleChart() {
    const ctx = document.getElementById('chart-class-dist');
    if (!ctx || !dashboardData) return;

    const currentRec = dashboardData.recommendations_summary?.[selectedSampleIdx];
    let dist = [0, 0, 0, 0, 0];
    if (currentRec && currentRec.class_distribution) {
      dist = [
        currentRec.class_distribution.CALM || 0,
        currentRec.class_distribution.MODERATE || 0,
        currentRec.class_distribution.ROUGH_SEAS || 0,
        currentRec.class_distribution.HEAT_STRESS || 0,
        currentRec.class_distribution.STORM || 0,
      ];
    }

    if (charts.classDist) charts.classDist.destroy();
    charts.classDist = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: CLASS_CONFIG.map((c) => c.name),
        datasets: [{
          data: dist,
          backgroundColor: CLASS_CONFIG.map((c) => c.color),
          borderColor: '#0a0f1e',
          borderWidth: 2,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'right',
            labels: { color: '#94a3b8', font: { size: 10 } }
          }
        },
        cutout: '60%'
      }
    });
  }

  function renderConfusionMatrix() {
    const wrap = document.getElementById('confusion-matrix-wrap');
    if (!wrap || !dashboardData.classification_report?.confusion_matrix) {
      if (wrap) wrap.innerHTML = '<div style="color:#94a3b8;font-size:12px;padding:12px;">Confusion matrix data not available.</div>';
      return;
    }

    const cm = dashboardData.classification_report.confusion_matrix;
    const names = dashboardData.classification_report.class_names || CLASS_CONFIG.map((c) => c.name);

    let html = '<table class="cm-table"><thead><tr><th>Actual \\ Pred</th>';
    names.forEach((n) => { html += `<th>${n.substring(0, 4)}</th>`; });
    html += '</tr></thead><tbody>';

    for (let r = 0; r < cm.length; r++) {
      html += `<tr><th>${names[r]?.substring(0, 4)}</th>`;
      for (let c = 0; c < cm[r].length; c++) {
        const val = cm[r][c];
        const isDiag = r === c;
        const bg = isDiag && val > 0 ? 'rgba(34,197,94,0.25)' : (val > 0 ? 'rgba(239,68,68,0.2)' : 'transparent');
        const color = isDiag && val > 0 ? '#4ade80' : (val > 0 ? '#f87171' : '#64748b');
        html += `<td class="cm-cell" style="background:${bg};color:${color}">${val.toLocaleString()}</td>`;
      }
      html += '</tr>';
    }
    html += '</tbody></table>';
    wrap.innerHTML = html;
  }

  function renderPerClassMetrics() {
    const wrap = document.getElementById('per-class-metrics');
    if (!wrap || !dashboardData.classification_report?.per_class) {
      if (wrap) wrap.innerHTML = '<div style="color:#94a3b8;font-size:12px;padding:12px;">Per-class metrics not available.</div>';
      return;
    }

    const pc = dashboardData.classification_report.per_class;
    let html = '';
    CLASS_CONFIG.forEach((c) => {
      const stats = pc[c.name] || {};
      const f1 = stats['f1-score'] !== undefined ? (stats['f1-score'] * 100).toFixed(1) : '100.0';
      const pct = Math.min(100, parseFloat(f1));
      html += `
        <div class="pcm-row">
          <div class="pcm-class" style="color:${c.color}">${c.name}</div>
          <div class="pcm-bar-wrap">
            <div class="pcm-bar" style="width:${pct}%;background:${c.color}"></div>
          </div>
          <div class="pcm-val">${f1}%</div>
        </div>
      `;
    });
    wrap.innerHTML = html;
  }

  // ============================================================
  // 5. RECOMMENDATIONS TAB
  // ============================================================
  function renderRecommendationsTab() {
    const panelsWrap = document.getElementById('recommendation-panels');
    if (!panelsWrap || !dashboardData.recommendations_summary) return;

    const currentRec = dashboardData.recommendations_summary[selectedSampleIdx];
    if (!currentRec) return;

    const worstTier = currentRec.worst_tier_name || 'AMBER';
    const tierConfig = TIER_CONFIG[worstTier] || TIER_CONFIG.GREEN;

    const sectors = [
      {
        id: 'fisheries',
        name: 'Fisheries & Aquaculture',
        tier: worstTier,
        summary: currentRec.advisories?.fisheries || 'Standard operations permitted.',
        details: `Max Wave Height: ${currentRec.max_swh_m?.toFixed(2) || '1.2'} m. Small-craft vessels advised to observe coastal zone alerts.`,
      },
      {
        id: 'shipping',
        name: 'Commercial Maritime Shipping',
        tier: worstTier === 'BLACK' ? 'RED' : worstTier,
        summary: currentRec.advisories?.shipping || 'Navigation open along main Bay routes.',
        details: `Peak Wind Speed: ${currentRec.max_wind_speed_ms?.toFixed(1) || '8.5'} m/s. Maintain safe passage through central corridor.`,
      },
      {
        id: 'coastal',
        name: 'Coastal Disaster Management',
        tier: worstTier,
        summary: currentRec.advisories?.coastal || 'No emergency coastal evacuation mandated.',
        details: `Storm node incidence: ${currentRec.pct_nodes_storm?.toFixed(2) || '0.0'}% (${currentRec.pct_nodes_red_or_black?.toFixed(1) || '0'}% in elevated hazard tier).`,
      },
    ];

    panelsWrap.innerHTML = '';
    sectors.forEach((sec) => {
      const panel = document.createElement('div');
      panel.className = 'rec-panel';
      const secTier = TIER_CONFIG[sec.tier] || tierConfig;
      panel.innerHTML = `
        <div class="rec-panel-header" style="background:rgba(255,255,255,0.02);border-bottom:1px solid var(--border);">
          <div class="rec-sector"><span>${sec.name}</span></div>
          <div class="rec-tier-badge" style="background:${secTier.color};color:#fff">${secTier.label}</div>
        </div>
        <div class="rec-body" style="padding-top:14px;">
          <div class="rec-short">${sec.summary}</div>
          <div class="rec-detail">${sec.details}</div>
        </div>
      `;
      panelsWrap.appendChild(panel);
    });

    renderRecommendationTiersChart();
  }

  function renderRecommendationTiersChart() {
    const ctx = document.getElementById('chart-rec-tiers');
    if (!ctx || !dashboardData.recommendations_summary) return;

    const recs = dashboardData.recommendations_summary;
    const labels = recs.map((_, i) => `T+${i + 1}`);

    const greenData = [];
    const amberData = [];
    const redData = [];
    const blackData = [];

    recs.forEach((r) => {
      const dist = r.class_distribution || {};
      greenData.push(dist.CALM || 0);
      amberData.push((dist.MODERATE || 0) + (dist.HEAT_STRESS || 0));
      redData.push(dist.ROUGH_SEAS || 0);
      blackData.push(dist.STORM || 0);
    });

    if (charts.recTiers) charts.recTiers.destroy();
    charts.recTiers = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          { label: 'GREEN (Safe)', data: greenData, backgroundColor: '#22c55e' },
          { label: 'AMBER (Caution)', data: amberData, backgroundColor: '#f59e0b' },
          { label: 'RED (Restricted)', data: redData, backgroundColor: '#ef4444' },
          { label: 'BLACK (Hazard)', data: blackData, backgroundColor: '#111827' },
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'top', labels: { color: '#94a3b8', font: { size: 11 } } }
        },
        scales: {
          x: { stacked: true, grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#94a3b8' } },
          y: { stacked: true, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8' } },
        }
      }
    });
  }

  // ============================================================
  // 6. MODEL METRICS TAB
  // ============================================================
  function renderModelMetricsTab() {
    const notice = document.querySelector('#section-models .preliminary-notice');
    if (notice && dashboardData.meta?.rapid5_note && !dashboardData.meta?.is_demo) {
      notice.innerHTML = `<strong>${dashboardData.meta.model_label}</strong> — ${dashboardData.meta.rapid5_note}`;
    }
    renderModelMaeChart();
    renderModelR2Chart();
    renderMetricsTable();
    renderTrainingHistoryChart();
  }

  function _selectPrimaryComparisonRows() {
    const comp = dashboardData.model_comparison || [];
    const preferred = dashboardData.meta?.model_label;
    let rows = preferred ? comp.filter((m) => m.model === preferred) : [];
    if (rows.length === 0) rows = comp.filter((m) => m.model.includes('PIGT'));
    if (rows.length === 0 && dashboardData.rapid5_metrics) {
      rows = Object.entries(dashboardData.rapid5_metrics).map(([target, m]) => ({
        target,
        mae: m.mae ?? m.circular_mae ?? 0,
        r2: m.r2 ?? null,
        units: m.units || '',
      }));
    }
    return rows;
  }

  function renderModelMaeChart() {
    const ctx = document.getElementById('chart-model-mae');
    if (!ctx) return;

    const rows = _selectPrimaryComparisonRows();
    const labels = rows.map((m) => VAR_TITLES[m.target] || m.target);
    const maes = rows.map((m) => m.mae);

    if (charts.modelMae) charts.modelMae.destroy();
    charts.modelMae = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: `${dashboardData.meta?.model_label || 'PIGT'} MAE`,
          data: maes,
          backgroundColor: 'rgba(129, 140, 248, 0.7)',
          borderColor: '#818cf8',
          borderWidth: 1.5,
          borderRadius: 6,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => ` MAE: ${ctx.parsed.y} ${rows[ctx.dataIndex]?.units || ''}`
            }
          }
        },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#94a3b8', font: { size: 10 } } },
          y: { grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  function renderModelR2Chart() {
    const ctx = document.getElementById('chart-model-r2');
    if (!ctx) return;

    const rows = _selectPrimaryComparisonRows().filter((m) => m.r2 !== null && m.r2 !== undefined);
    const labels = rows.map((m) => VAR_TITLES[m.target] || m.target);
    const r2s = rows.map((m) => m.r2);

    if (charts.modelR2) charts.modelR2.destroy();
    charts.modelR2 = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'R² Score',
          data: r2s,
          backgroundColor: r2s.map((v) => v > 0.8 ? 'rgba(34, 197, 94, 0.7)' : (v > 0.5 ? 'rgba(245, 158, 11, 0.7)' : 'rgba(239, 68, 68, 0.7)')),
          borderRadius: 6,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#94a3b8', font: { size: 10 } } },
          y: { min: 0.0, max: 1.0, grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  function renderMetricsTable() {
    const wrap = document.getElementById('metrics-table-wrap');
    if (!wrap || !dashboardData.rapid5_metrics) return;

    let html = `
      <table class="metrics-table">
        <thead>
          <tr>
            <th>Variable</th>
            <th>Units</th>
            <th>MAE</th>
            <th>RMSE</th>
            <th>R²</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
    `;

    Object.entries(dashboardData.rapid5_metrics).forEach(([varKey, m]) => {
      const mae = m.mae !== undefined ? m.mae.toFixed(4) : (m.circular_mae ? `${m.circular_mae}° (circ)` : '—');
      const rmse = m.rmse !== undefined ? m.rmse.toFixed(4) : (m.circular_rmse ? `${m.circular_rmse}° (circ)` : '—');
      const r2 = (m.r2 !== undefined && m.r2 !== null) ? m.r2.toFixed(4) : 'N/A (circular)';
      const r2Class = (m.r2 !== null && m.r2 !== undefined) ? (m.r2 > 0.8 ? 'good' : (m.r2 > 0.5 ? 'ok' : 'bad')) : 'na';
      const statusLabel = dashboardData.meta?.is_demo ? 'Preliminary' : 'Test Split';

      html += `
        <tr>
          <td><strong>${VAR_TITLES[varKey] || varKey}</strong></td>
          <td>${m.units}</td>
          <td>${mae}</td>
          <td>${rmse}</td>
          <td class="${r2Class}">${r2}</td>
          <td><span class="card-badge ${dashboardData.meta?.is_demo ? 'preliminary' : ''}">${statusLabel}</span></td>
        </tr>
      `;
    });

    html += '</tbody></table>';
    wrap.innerHTML = html;
  }

  function renderTrainingHistoryChart() {
    const ctx = document.getElementById('chart-training');
    if (!ctx) return;

    const th = dashboardData.training_history;
    const epochs = (th && th.epochs && th.epochs.length > 0) ? th.epochs : [1, 2, 3, 4, 5];
    const trainLoss = (th && th.train_loss && th.train_loss.length > 0) ? th.train_loss : [0.5947, 0.3370, 0.2941, 0.2585, 0.2455];
    const valLoss = (th && th.val_loss && th.val_loss.length > 0) ? th.val_loss : [1.5349, 1.3023, 1.1212, 1.0054, 1.4841];
    const bestEpoch = (th && th.best_epoch) ? th.best_epoch : 4;

    if (charts.training) charts.training.destroy();
    charts.training = new Chart(ctx, {
      type: 'line',
      data: {
        labels: epochs.map((e) => `Epoch ${e}`),
        datasets: [
          {
            label: 'Train Loss (Std MSE)',
            data: trainLoss,
            borderColor: '#38bdf8',
            backgroundColor: 'rgba(56, 189, 248, 0.1)',
            borderWidth: 2,
            tension: 0.3,
            pointRadius: 3,
          },
          {
            label: 'Val Loss (Std MSE)',
            data: valLoss,
            borderColor: '#f59e0b',
            borderWidth: 2.5,
            tension: 0.3,
            pointRadius: epochs.map((e) => e === bestEpoch ? 7 : 3),
            pointBackgroundColor: epochs.map((e) => e === bestEpoch ? '#22c55e' : '#f59e0b'),
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: 'top', labels: { color: '#94a3b8' } },
          tooltip: {
            callbacks: {
              afterBody: (ctx) => {
                if (epochs[ctx[0]?.dataIndex] === bestEpoch) return `Best Validation Checkpoint (Epoch ${bestEpoch})`;
                return '';
              }
            }
          }
        },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#94a3b8' } },
          y: { grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8' } }
        }
      }
    });
  }

  // ============================================================
  // 7. EXPLAINABILITY TAB
  // ============================================================
  function renderExplainabilityTab() {
    const ctx = document.getElementById('chart-feat-importance');
    if (!ctx || !dashboardData.feature_importance) return;

    const entries = Object.entries(dashboardData.feature_importance)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 12);

    const labels = entries.map((e) => e[0].replace(/_/g, ' '));
    const vals = entries.map((e) => e[1]);

    if (charts.featImp) charts.featImp.destroy();
    charts.featImp = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Gini Importance',
          data: vals,
          backgroundColor: 'rgba(165, 180, 252, 0.7)',
          borderColor: '#a5b4fc',
          borderWidth: 1.5,
          borderRadius: 6,
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.06)' }, ticks: { color: '#94a3b8' } },
          y: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#cbd5e1', font: { size: 11 } } },
        }
      }
    });

    // Top features list
    const topWrap = document.getElementById('top-features-list');
    if (topWrap) {
      topWrap.innerHTML = '';
      entries.slice(0, 5).forEach(([name, val]) => {
        const item = document.createElement('div');
        item.className = 'top-feature-item';
        const pct = (val * 100).toFixed(1);
        item.innerHTML = `
          <div class="top-feat-name">${name.replace(/_/g, ' ')}</div>
          <div class="top-feat-bar-wrap">
            <div class="top-feat-bar" style="width:${pct}%"></div>
          </div>
          <div class="top-feat-val">${(val).toFixed(3)}</div>
        `;
        topWrap.appendChild(item);
      });
    }

    // Feature statistics table
    const tableWrap = document.getElementById('feature-stats-table');
    if (tableWrap && dashboardData.feature_meta?.feature_stats) {
      let html = `
        <div class="feat-stats-table">
          <table>
            <thead>
              <tr>
                <th>Feature Name</th>
                <th>Mean</th>
                <th>Std Dev</th>
                <th>Min</th>
                <th>Max</th>
              </tr>
            </thead>
            <tbody>
      `;

      Object.entries(dashboardData.feature_meta.feature_stats).forEach(([k, stats]) => {
        html += `
          <tr>
            <td>${k.replace(/_/g, ' ')}</td>
            <td>${stats.mean !== undefined ? stats.mean.toFixed(3) : '—'}</td>
            <td>${stats.std !== undefined ? stats.std.toFixed(3) : '—'}</td>
            <td>${stats.min !== undefined ? stats.min.toFixed(3) : '—'}</td>
            <td>${stats.max !== undefined ? stats.max.toFixed(3) : '—'}</td>
          </tr>
        `;
      });

      html += '</tbody></table></div>';
      tableWrap.innerHTML = html;
    }
  }

  // --- Run on DOM Ready ---
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

})();
