/* CoffeePulse AI – Dashboard JS */
// Auto-detect API base: use relative path when served from Flask, else fallback to localhost
const API = (location.protocol === 'file:') ? 'http://localhost:5000/api' : '/api';
let priceChart, forecastChart, rsiChart, weatherChart, tradeChart, radarChart, sentimentGauge;
let currentPeriod = '1m';

/* ── Utility ── */
const $ = id => document.getElementById(id);
const fmt = (n, d=3) => n != null ? (+n).toFixed(d) : '—';
const fmtPct = n => n != null ? `${n > 0 ? '+' : ''}${(+n).toFixed(2)}%` : '—';

function showToast(msg, dur=3000) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), dur);
}

function setEl(id, val) {
  const el = $(id);
  if (el) { el.textContent = val; el.classList.add('flash'); setTimeout(()=>el.classList.remove('flash'),800); }
}

function applyChange(id, pct) {
  const el = $(id);
  if (!el) return;
  el.textContent = fmtPct(pct);
  el.className = 'kpi-change ' + (pct > 0 ? 'up' : pct < 0 ? 'down' : '');
}

/* ── Loading ── */
function hideLoader() {
  $('loading-overlay').classList.add('hidden');
}

/* ── Fetch helpers ── */
async function fetchJSON(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

/* ── Chart defaults ── */
Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = 'rgba(255,255,255,0.07)';
Chart.defaults.font.family = "'Inter', sans-serif";

function baseLineOpts(extra={}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode:'index', intersect:false },
    plugins: { legend:{ display:false }, tooltip:{ backgroundColor:'#1c2030', borderColor:'rgba(255,255,255,0.1)', borderWidth:1, padding:10, titleFont:{weight:'bold'} } },
    scales: {
      x: { type:'time', time:{ unit:'month' }, grid:{ color:'rgba(255,255,255,0.04)' }, ticks:{ maxTicksLimit:10 } },
      y: { grid:{ color:'rgba(255,255,255,0.04)' }, ticks:{ callback: v => '$'+v.toFixed(3) } }
    },
    ...extra
  };
}

/* ══ Snapshot / KPI ══ */
async function loadSnapshot() {
  const d = await fetchJSON('/snapshot');
  const p = d.price, tech = d.technicals, fx = d.fx;

  setEl('kv-price', '$' + fmt(p.current_usd));
  applyChange('kv-change', p.change_pct);
  setEl('kv-inr', '₹' + fmt(p.inr_per_kg, 2));
  setEl('kv-rate-inr', `Rate: ${fmt(fx.USD_INR,2)}`);
  setEl('kv-rsi', fmt(tech.rsi14, 1));
  const rsiLbl = tech.rsi14 > 70 ? 'Overbought' : tech.rsi14 < 30 ? 'Oversold' : 'Neutral';
  setEl('kv-rsi-label', rsiLbl);
  setEl('kv-vol', fmt(tech.vol_30d));
  setEl('kv-ma', `${fmt(tech.ma7)} / ${fmt(tech.ma30)}`);
  setEl('kv-ma-signal', tech.ma7 > tech.ma30 ? '📈 Golden Cross' : '📉 Death Cross');

  const sigEl = $('kv-signal');
  if (sigEl) {
    sigEl.textContent = tech.signal;
    const colors = { BUY:'#22c55e', SELL:'#ef4444', HOLD:'#fbbf24', OVERBOUGHT:'#f97316', OVERSOLD:'#38bdf8' };
    sigEl.style.background = `${colors[tech.signal] || '#94a3b8'}22`;
    sigEl.style.color = colors[tech.signal] || '#94a3b8';
    sigEl.style.border = `1px solid ${colors[tech.signal] || '#94a3b8'}55`;
  }

  // Ticker
  const dir = p.change_pct > 0 ? '▲' : '▼';
  $('tick-arabica').innerHTML = `☕ Arabica KC=F: <strong>${dir} $${fmt(p.current_usd)} (${fmtPct(p.change_pct)})</strong>`;
  $('tick-inr').innerHTML = `USD/INR: <strong>${fmt(fx.USD_INR,2)}</strong>`;
  $('tick-brl').innerHTML = `USD/BRL: <strong>${fmt(fx.USD_BRL,2)}</strong>`;
  $('tick-sentiment').innerHTML = `Sentiment: <strong>${d.sentiment.sentiment_label}</strong>`;
  $('tick-signal').innerHTML = `Signal: <strong>${tech.signal}</strong>`;
  $('tick-rsi').innerHTML = `RSI-14: <strong>${fmt(tech.rsi14,1)}</strong>`;

  // Last updated
  if (d.timestamp) {
    const t = new Date(d.timestamp + 'Z');
    $('last-updated-text').textContent = `Updated ${t.toLocaleTimeString()}`;
  }
}

/* ══ Price Chart ══ */
async function loadPriceChart(period='1m') {
  const d = await fetchJSON(`/indicators`);
  const cut = { '1w':7,'1m':30,'3m':90,'6m':182,'1y':365,'2y':730 }[period] || 30;
  const slice = d.slice(-cut);
  const labels = slice.map(r => r.date);

  const ds = (label, key, color, fill=false, extra={}) => ({
    label, data: slice.map(r=>r[key]),
    borderColor: color, backgroundColor: fill ? color+'22' : 'transparent',
    borderWidth: fill?0:2, pointRadius:0, fill, tension:0.3, ...extra
  });

  const config = {
    type:'line',
    data: {
      labels,
      datasets: [
        { label:'BB Upper', data:slice.map(r=>r.bb_upper), borderColor:'rgba(99,102,241,0.3)', backgroundColor:'rgba(99,102,241,0.05)', borderWidth:1, borderDash:[4,4], pointRadius:0, fill:'+1', tension:0.3 },
        { label:'BB Lower', data:slice.map(r=>r.bb_lower), borderColor:'rgba(99,102,241,0.3)', backgroundColor:'rgba(99,102,241,0.05)', borderWidth:1, borderDash:[4,4], pointRadius:0, fill:false, tension:0.3 },
        ds('MA-30','ma30','#a78bfa'),
        ds('MA-7','ma7','#38bdf8'),
        { label:'Price', data:slice.map(r=>r.price), borderColor:'#f97316', backgroundColor:'rgba(249,115,22,0.08)', borderWidth:2.5, pointRadius:0, fill:true, tension:0.3 },
      ]
    },
    options: baseLineOpts()
  };

  if (priceChart) priceChart.destroy();
  priceChart = new Chart($('price-chart'), config);
}

/* ══ Forecast Chart ══ */
async function loadForecast() {
  const fc = await fetchJSON('/forecast');
  const sum = fc.summary;

  setEl('fm-7d', '$' + fmt(sum.short_term_avg_7d));
  setEl('fm-30d', '$' + fmt(sum.medium_term_avg_30d));
  setEl('fm-trend', sum.trend_direction);
  setEl('fm-conf', (sum.confidence_score * 100).toFixed(1) + '%');

  const last = sum.last_known_price;
  const ch7 = (sum.short_term_avg_7d - last)/last*100;
  const ch30 = (sum.medium_term_avg_30d - last)/last*100;
  const el7 = $('fm-7d-chg'); if(el7){ el7.textContent=fmtPct(ch7); el7.className='fmeta-chg '+(ch7>0?'up':'down'); }
  const el30 = $('fm-30d-chg'); if(el30){ el30.textContent=fmtPct(ch30); el30.className='fmeta-chg '+(ch30>0?'up':'down'); }

  // Trend color
  const tEl = $('fm-trend');
  if (tEl) tEl.style.color = sum.trend_direction==='UP'?'#22c55e':sum.trend_direction==='DOWN'?'#ef4444':'#fbbf24';

  // Confidence bar
  const bar = $('conf-bar');
  if (bar) setTimeout(() => bar.style.width = (sum.confidence_score*100)+'%', 300);

  // Forecast chart
  const labels = fc.dates;
  const config = {
    type:'line',
    data: {
      labels,
      datasets: [
        { label:'CI Upper', data:fc.ci_upper, borderColor:'transparent', backgroundColor:'rgba(249,115,22,0.08)', pointRadius:0, fill:'+1', tension:0.3 },
        { label:'CI Lower', data:fc.ci_lower, borderColor:'transparent', backgroundColor:'rgba(249,115,22,0.08)', pointRadius:0, fill:false, tension:0.3 },
        { label:'ARIMA', data:fc.arima, borderColor:'#22d3ee', borderWidth:1.5, borderDash:[5,4], pointRadius:0, fill:false, tension:0.3 },
        { label:'Seasonal', data:fc.prophet_like, borderColor:'#a78bfa', borderWidth:1.5, borderDash:[3,3], pointRadius:0, fill:false, tension:0.3 },
        { label:'ML Ridge', data:fc.ml_ridge, borderColor:'#4ade80', borderWidth:1.5, borderDash:[2,3], pointRadius:0, fill:false, tension:0.3 },
        { label:'Ensemble', data:fc.predictions, borderColor:'#f97316', borderWidth:3, pointRadius:0, fill:false, tension:0.3 },
      ]
    },
    options: baseLineOpts({ scales:{ x:{ type:'time', time:{unit:'day'}, grid:{color:'rgba(255,255,255,0.04)'}, ticks:{maxTicksLimit:8} }, y:{ grid:{color:'rgba(255,255,255,0.04)'}, ticks:{callback:v=>'$'+v.toFixed(3)} } } })
  };
  if (forecastChart) forecastChart.destroy();
  forecastChart = new Chart($('forecast-chart'), config);
}

/* ══ RSI Chart ══ */
async function loadRSIChart() {
  const d = await fetchJSON('/indicators');
  const slice = d.slice(-90);
  const labels = slice.map(r=>r.date);
  const rsiData = slice.map(r=>r.rsi);

  const bgColors = rsiData.map(v => v>70?'rgba(239,68,68,0.7)':v<30?'rgba(34,197,94,0.7)':'rgba(56,189,248,0.7)');

  const config = {
    type:'bar',
    data:{ labels, datasets:[{ label:'RSI-14', data:rsiData, backgroundColor:bgColors, borderRadius:2 }] },
    options:{
      responsive:true, maintainAspectRatio:false,
      plugins:{ legend:{display:false}, annotation:{ annotations:{ ob:{ type:'line', y:70, borderColor:'rgba(239,68,68,0.5)', borderWidth:1, borderDash:[4,4] }, os:{ type:'line', y:30, borderColor:'rgba(34,197,94,0.5)', borderWidth:1, borderDash:[4,4] } } } },
      scales:{
        x:{ type:'time', time:{unit:'month'}, grid:{color:'rgba(255,255,255,0.04)'}, ticks:{maxTicksLimit:6} },
        y:{ min:0, max:100, grid:{color:'rgba(255,255,255,0.04)'}, ticks:{ callback:v=>v } }
      }
    }
  };
  if (rsiChart) rsiChart.destroy();
  rsiChart = new Chart($('rsi-chart'), config);
}

/* ══ Weather ══ */
async function loadWeather() {
  const data = await fetchJSON('/weather');
  const grid = $('weather-grid');
  grid.innerHTML = '';

  const icons = { 'Brazil (São Paulo)':'🇧🇷', 'Vietnam (Ho Chi Minh)':'🇻🇳', 'Colombia (Bogotá)':'🇨🇴', 'Ethiopia (Addis Ababa)':'🇪🇹' };
  const weatherColors = { 'Brazil (São Paulo)':'#f97316', 'Vietnam (Ho Chi Minh)':'#22d3ee', 'Colombia (Bogotá)':'#4ade80', 'Ethiopia (Addis Ababa)':'#fbbf24' };

  const allDates = [];
  const allPrecip = {};

  for (const [region, d] of Object.entries(data)) {
    const temps = d.temp_max.filter(v=>v!=null);
    const precip = d.precip.filter(v=>v!=null);
    const winds = d.wind.filter(v=>v!=null);
    const avgT = (temps.reduce((a,b)=>a+b,0)/temps.length).toFixed(1);
    const avgP = (precip.reduce((a,b)=>a+b,0)/precip.length).toFixed(1);
    const avgW = (winds.reduce((a,b)=>a+b,0)/winds.length).toFixed(1);

    const card = document.createElement('div');
    card.className = 'weather-card';
    card.innerHTML = `
      <div class="weather-region">${icons[region]||'🌍'} ${region}</div>
      <div style="display:flex;align-items:center;gap:12px">
        <div class="weather-temp">${avgT}°C</div>
        <div class="weather-icon">🌡️</div>
      </div>
      <div class="weather-stat">Precipitation <span>${avgP} mm/day</span></div>
      <div class="weather-stat">Wind Speed <span>${avgW} km/h</span></div>
      <div style="height:4px;background:rgba(255,255,255,0.07);border-radius:2px;margin-top:10px">
        <div style="height:100%;width:${Math.min(avgP/20*100,100)}%;background:${weatherColors[region]};border-radius:2px;transition:width 1s"></div>
      </div>`;
    grid.appendChild(card);

    if (d.dates) { allDates.push(...d.dates); allPrecip[region] = { dates:d.dates, precip:d.precip }; }
  }

  // Weather chart
  const regionColors = ['#f97316','#22d3ee','#4ade80','#fbbf24'];
  const datasets = Object.entries(allPrecip).map(([region, d], i) => ({
    label: region.split(' ')[0],
    data: d.dates.map((dt,j) => ({ x:dt, y:d.precip[j] })),
    borderColor: regionColors[i], backgroundColor:'transparent', borderWidth:1.5, pointRadius:0, tension:0.3
  }));

  const wConfig = {
    type:'line',
    data:{ datasets },
    options:{ responsive:true, maintainAspectRatio:false, interaction:{mode:'index',intersect:false},
      plugins:{ legend:{ display:true, labels:{ color:'#94a3b8', boxWidth:10, font:{size:11} } } },
      scales:{ x:{type:'time',time:{unit:'week'},grid:{color:'rgba(255,255,255,0.04)'},ticks:{maxTicksLimit:8}}, y:{grid:{color:'rgba(255,255,255,0.04)'},ticks:{callback:v=>v+'mm'}} } }
  };
  if (weatherChart) weatherChart.destroy();
  weatherChart = new Chart($('weather-chart'), wConfig);
}

/* ══ Sentiment ══ */
async function loadSentiment() {
  const snap = await fetchJSON('/snapshot');
  const sent = snap.sentiment;
  const trade = snap.trade;

  // News feed
  const feed = $('news-feed');
  feed.innerHTML = '';
  (sent.articles||[]).forEach(a => {
    const cls = a.polarity>0.05?'pos':a.polarity<-0.05?'neg':'neu';
    const div = document.createElement('div');
    div.className = 'news-item';
    div.innerHTML = `<span class="news-polarity ${cls}">${a.polarity>0?'+':''}${a.polarity.toFixed(2)}</span><span class="news-headline">${a.headline}</span>`;
    feed.appendChild(div);
  });

  setEl('gauge-label', sent.sentiment_label);
  setEl('gauge-score', `Avg polarity: ${fmt(sent.avg_polarity,4)}`);

  // Sentiment doughnut
  const pol = sent.avg_polarity;
  const normalized = Math.min(Math.max((pol + 1) / 2, 0), 1);
  const gaugeColor = pol>0.05?'#22c55e':pol<-0.05?'#ef4444':'#fbbf24';
  const gConfig = {
    type:'doughnut',
    data:{ datasets:[{ data:[normalized*100,(1-normalized)*100], backgroundColor:[gaugeColor,'rgba(255,255,255,0.06)'], borderWidth:0, circumference:180, rotation:270 }] },
    options:{ responsive:true, maintainAspectRatio:true, cutout:'75%', plugins:{legend:{display:false},tooltip:{enabled:false}} }
  };
  if (sentimentGauge) sentimentGauge.destroy();
  sentimentGauge = new Chart($('sentiment-gauge'), gConfig);

  // Trade bar chart
  const countries = Object.keys(trade.exports_thousand_bags);
  const vals = Object.values(trade.exports_thousand_bags);
  const tConfig = {
    type:'bar',
    data:{ labels:countries, datasets:[{ label:'Exports (k bags)', data:vals, backgroundColor:['#f97316','#22d3ee','#4ade80','#fbbf24','#a78bfa','#38bdf8'], borderRadius:6 }] },
    options:{ responsive:true, maintainAspectRatio:false, indexAxis:'y', plugins:{legend:{display:false}},
      scales:{ x:{grid:{color:'rgba(255,255,255,0.04)'},ticks:{callback:v=>v+'k'}}, y:{grid:{display:false}} } }
  };
  if (tradeChart) tradeChart.destroy();
  tradeChart = new Chart($('trade-chart'), tConfig);
}

/* ══ Recommendation ══ */
async function loadRecommendation() {
  const rec = await fetchJSON('/recommendation');

  const badge = $('rec-badge');
  if (badge) {
    badge.textContent = rec.action;
    badge.style.background = (rec.color||'#f97316')+'22';
    badge.style.color = rec.color||'#f97316';
    badge.style.border = `1px solid ${rec.color||'#f97316'}55`;
  }
  setEl('rec-confidence', `Confidence: ${(rec.confidence*100).toFixed(1)}%`);
  const advEl = $('rec-advice');
  if (advEl) advEl.textContent = rec.advice;

  const ch7El = $('rec-7d');
  if (ch7El) { ch7El.textContent = fmtPct(rec.change_7d_pct); ch7El.style.color = rec.change_7d_pct>0?'#22c55e':'#ef4444'; }
  const ch30El = $('rec-30d');
  if (ch30El) { ch30El.textContent = fmtPct(rec.change_30d_pct); ch30El.style.color = rec.change_30d_pct>0?'#22c55e':'#ef4444'; }
  setEl('rec-buy', rec.best_buy_date);
  setEl('rec-sell', rec.best_sell_date);

  const riskEl = $('rec-risk');
  if (riskEl) {
    riskEl.textContent = rec.risk_level;
    riskEl.style.color = rec.risk_level==='HIGH'?'#ef4444':rec.risk_level==='MEDIUM'?'#fbbf24':'#22c55e';
  }
  setEl('rec-score', rec.score > 0 ? `+${rec.score}` : rec.score);

  // Radar chart
  const rConf = {
    type:'radar',
    data:{ labels:['Trend','Momentum','Sentiment','ML Signal','Volatility adj.','Volume'],
      datasets:[{
        label:'Signal Strength',
        data:[
          Math.min(Math.max((rec.score+4)/8*100,0),100),
          Math.min(Math.max(rec.confidence*100,0),100),
          Math.min(Math.max((rec.change_30d_pct+10)/20*100,0),100),
          Math.min(Math.max((rec.score>0?60:40),0),100),
          Math.min(Math.max(100-rec.risk_level==='HIGH'?70:rec.risk_level==='MEDIUM'?50:30,0),100),
          Math.min(Math.max(rec.confidence*90,0),100),
        ],
        backgroundColor:'rgba(249,115,22,0.15)', borderColor:'#f97316', borderWidth:2, pointBackgroundColor:'#f97316', pointRadius:4
      }]
    },
    options:{ responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}},
      scales:{ r:{ min:0, max:100, grid:{color:'rgba(255,255,255,0.08)'}, pointLabels:{color:'#94a3b8',font:{size:12}}, ticks:{display:false} } } }
  };
  if (radarChart) radarChart.destroy();
  radarChart = new Chart($('radar-chart'), rConf);
}

/* ══ Nav scroll highlight ══ */
function setupNav() {
  const sections = document.querySelectorAll('.section');
  const links = document.querySelectorAll('.nav-link');
  const obs = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        links.forEach(l => l.classList.toggle('active', l.dataset.section === e.target.id));
      }
    });
  }, { threshold:0.3 });
  sections.forEach(s => obs.observe(s));
}

/* ══ Period buttons ══ */
function setupPeriodBtns() {
  document.querySelectorAll('.period-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.period-btn').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      currentPeriod = btn.dataset.period;
      await loadPriceChart(currentPeriod);
    });
  });
}

/* ══ Refresh button ══ */
function setupRefresh() {
  $('btn-refresh').addEventListener('click', async () => {
    showToast('🔄 Refreshing all data sources…');
    await fetch(API+'/refresh', {method:'POST'}).catch(()=>{});
    await new Promise(r=>setTimeout(r,3000));
    await loadAll();
    showToast('✅ Data refreshed!');
  });
}

/* ══ Main loader ══ */
async function loadAll() {
  try {
    $('loader-sub').textContent = 'Fetching market snapshot…';
    await loadSnapshot();
    $('loader-sub').textContent = 'Building price charts…';
    await loadPriceChart(currentPeriod);
    $('loader-sub').textContent = 'Running ML forecast…';
    await loadForecast();
    $('loader-sub').textContent = 'Loading technical indicators…';
    await loadRSIChart();
    $('loader-sub').textContent = 'Fetching weather data…';
    await loadWeather();
    $('loader-sub').textContent = 'Analyzing sentiment…';
    await loadSentiment();
    $('loader-sub').textContent = 'Generating AI recommendation…';
    await loadRecommendation();
    hideLoader();
    showToast('✅ Market intelligence loaded!');
  } catch(err) {
    console.error('Load error:', err);
    $('loader-sub').textContent = '⚠️ Backend connecting… retrying in 5s';
    setTimeout(loadAll, 5000);
  }
}

/* ══ Init ══ */
document.addEventListener('DOMContentLoaded', () => {
  setupNav();
  setupPeriodBtns();
  setupRefresh();
  loadAll();
  // Auto-refresh every 5 minutes
  setInterval(loadAll, 300000);
});
