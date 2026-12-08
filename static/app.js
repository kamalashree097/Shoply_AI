/* ShoplyAI 10-Page Executive Analytics Dashboard */

const state = {
  activePage: 'overview',
  recMode: 'product',
  products: [],
  customers: [],
  inventoryItems: [],
  charts: {},
};

const PAGE_TITLES = {
  overview: 'Overview',
  sales: 'Sales Analytics',
  customers: 'Customer Analysis',
  products: 'Product Analysis',
  recommendations: 'AI Recommendations',
  churn: 'Churn Prediction',
  basket: 'Basket Analysis',
  forecast: 'Sales Forecasting',
  inventory: 'Inventory Intelligence',
  insights: 'Business Insights',
};

function fmtCurrency(n) {
  return '$' + Number(n || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });
}

function fmtDelta(val) {
  const num = Number(val || 0);
  return (num >= 0 ? '+' : '') + num.toFixed(1) + '%';
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(window.__toastTimer);
  window.__toastTimer = setTimeout(() => el.classList.add('hidden'), 3000);
}

async function fetchJSON(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function navigateTo(page) {
  state.activePage = page;
  document.querySelectorAll('.nav-item[data-page]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.page === page);
  });
  document.querySelectorAll('.page').forEach((sec) => {
    sec.classList.toggle('active', sec.id === `page-${page}`);
  });
  document.getElementById('pageTitle').textContent = PAGE_TITLES[page] || 'ShoplyAI';

  if (page === 'overview') loadOverview();
  if (page === 'sales') loadSalesAnalytics();
  if (page === 'customers') loadCustomerAnalysis();
  if (page === 'products') loadProductAnalysis();
  if (page === 'recommendations') loadRecommendationsPage();
  if (page === 'churn') loadChurnPage();
  if (page === 'basket') loadBasketPage();
  if (page === 'forecast') loadForecastPage();
  if (page === 'inventory') loadInventoryPage();
  if (page === 'insights') loadInsightsPage();
}
window.navigateTo = navigateTo;

/* -------------------- 1. OVERVIEW -------------------- */
async function loadOverview(periodOverride) {
  const period = periodOverride || document.getElementById('overviewPeriodSelect').value || 'yearly';
  const data = await fetchJSON(`/api/overview?period=${period}`);

  const { net_revenue, add_to_cart, product_sold, product_purchase } = data.kpis;
  document.getElementById('kpiRevenue').textContent = fmtCurrency(net_revenue.value);
  setDelta('kpiRevenueDelta', net_revenue.delta_pct);

  document.getElementById('kpiCart').textContent = fmtCurrency(add_to_cart.value);
  setDelta('kpiCartDelta', add_to_cart.delta_pct);

  document.getElementById('kpiSold').textContent = Number(product_sold.value).toLocaleString();
  setDelta('kpiSoldDelta', product_sold.delta_pct);

  document.getElementById('kpiPurchase').textContent = Number(product_purchase.value).toLocaleString();
  setDelta('kpiPurchaseDelta', product_purchase.delta_pct);

  document.getElementById('totalSalesSub').textContent = `${data.total_sales_count.toLocaleString()} Sales`;
  document.getElementById('topCountriesList').innerHTML = data.top_countries
    .map(
      (c) => `
      <div>
        <div class="country-row-head"><span>${c.country}</span><span class="muted">${c.sales}</span></div>
        <div class="progress-track"><div class="progress-fill" style="width:${c.pct}%; background:${c.color};"></div></div>
      </div>`
    )
    .join('');

  renderCustomersLineChart(data.customers_series);
  renderBuyerDonut(data.buyer_stats);

  document.getElementById('customerStatsBars').innerHTML = data.customer_statistics
    .map(
      (s) => `
      <div class="stat-bar-item">
        <div class="muted">${s.label}</div>
        <div class="stat-val">${s.value}%</div>
        <div class="progress-track"><div class="progress-fill" style="width:${Math.min(100, s.value)}%; background:${s.color};"></div></div>
        <div class="stat-delta"><span style="color:var(--green); font-weight:600;">▲ ${s.delta}</span> from last month</div>
      </div>`
    )
    .join('');

  document.getElementById('recentOrdersBody').innerHTML = data.recent_orders
    .map((o) => {
      const initials = o.product_name.split(' ').slice(0, 2).map((w) => w[0]).join('').toUpperCase();
      return `
        <tr>
          <td><span class="prod-thumb">${initials}</span></td>
          <td>#${o.order_id}</td>
          <td><strong>${o.product_name}</strong></td>
          <td>${o.order_date}</td>
          <td>×${o.quantity}</td>
          <td><strong>$${Number(o.total_amount).toFixed(0)}</strong></td>
        </tr>`;
    })
    .join('');
}

function setDelta(elId, val) {
  const el = document.getElementById(elId);
  el.textContent = fmtDelta(val);
  el.classList.remove('positive', 'negative');
  el.classList.add(val >= 0 ? 'positive' : 'negative');
}

function renderCustomersLineChart(series) {
  const ctx = document.getElementById('customersStatsChart').getContext('2d');
  if (state.charts.customersLine) state.charts.customersLine.destroy();
  state.charts.customersLine = new Chart(ctx, {
    type: 'line',
    data: {
      labels: series.map((s) => s.label),
      datasets: [
        { label: 'New customers', data: series.map((s) => s.new_customers), borderColor: '#0EA861', tension: 0.42, borderWidth: 2.3, pointRadius: 3, fill: false },
        { label: 'Repeated customers', data: series.map((s) => s.repeated_customers), borderColor: '#8B5CF6', tension: 0.42, borderWidth: 2.3, pointRadius: 3, fill: false },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false } },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { color: '#F3F4F6' } } },
    },
  });
}

function renderBuyerDonut(stats) {
  const ctx = document.getElementById('buyerDonutChart').getContext('2d');
  if (state.charts.buyerDonut) state.charts.buyerDonut.destroy();
  const female = stats.find((s) => s.label === 'Female') || stats[0];
  document.getElementById('donutCenterPct').textContent = `${Math.round(female.pct)}%`;
  document.getElementById('donutCenterLabel').textContent = female.label;

  state.charts.buyerDonut = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: stats.map((s) => s.label),
      datasets: [{ data: stats.map((s) => s.pct), backgroundColor: stats.map((s) => s.color), borderWidth: 0 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '66%',
      plugins: { legend: { display: false } },
      onClick: (_, els) => {
        if (els.length) {
          const item = stats[els[0].index];
          document.getElementById('donutCenterPct').textContent = `${Math.round(item.pct)}%`;
          document.getElementById('donutCenterLabel').textContent = item.label;
        }
      },
    },
  });

  document.getElementById('buyerLegend').innerHTML = stats
    .map(
      (s) => `
      <div class="buyer-legend-item" onclick="selectBuyerSlice('${s.label}', ${Math.round(s.pct)})">
        <div class="lbl"><span class="dot" style="background:${s.color}"></span>${s.label}</div>
        <div class="val">${Math.round(s.pct)}%</div>
      </div>`
    )
    .join('');
}

window.selectBuyerSlice = function (label, pct) {
  document.getElementById('donutCenterPct').textContent = `${pct}%`;
  document.getElementById('donutCenterLabel').textContent = label;
};

/* -------------------- 2. SALES ANALYTICS -------------------- */
async function loadSalesAnalytics() {
  const data = await fetchJSON('/api/sales-analytics');
  document.getElementById('salesKpiStrip').innerHTML = `
    <div class="card"><div class="muted">Cumulative Revenue</div><div class="kpi-value">${fmtCurrency(data.total_revenue)}</div><div class="muted">Across completed purchases</div></div>
    <div class="card"><div class="muted">Average Order Value</div><div class="kpi-value">$${data.avg_order_value.toFixed(0)}</div><div class="muted">Mean net spend per checkout</div></div>
    <div class="card"><div class="muted">Completed Orders</div><div class="kpi-value">${data.total_orders.toLocaleString()}</div><div class="muted">Verified fulfilled orders</div></div>
  `;

  const ctx1 = document.getElementById('salesRevenueChart').getContext('2d');
  if (state.charts.salesRev) state.charts.salesRev.destroy();
  state.charts.salesRev = new Chart(ctx1, {
    type: 'bar',
    data: {
      labels: data.monthly_trends.map((m) => m.year_month),
      datasets: [
        { label: 'Monthly Revenue ($)', data: data.monthly_trends.map((m) => m.revenue), backgroundColor: 'rgba(14,168,97,0.82)', borderRadius: 6, yAxisID: 'y' },
        { label: 'Orders Count', data: data.monthly_trends.map((m) => m.orders), type: 'line', borderColor: '#8B5CF6', borderWidth: 2.3, tension: 0.35, yAxisID: 'y1' },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { grid: { display: false } },
        y: { position: 'left', grid: { color: '#F3F4F6' } },
        y1: { position: 'right', grid: { display: false } },
      },
    },
  });

  const ctx2 = document.getElementById('paymentMethodChart').getContext('2d');
  if (state.charts.payMethod) state.charts.payMethod.destroy();
  state.charts.payMethod = new Chart(ctx2, {
    type: 'doughnut',
    data: {
      labels: data.payment_methods.map((p) => p.method),
      datasets: [{ data: data.payment_methods.map((p) => p.share_pct), backgroundColor: ['#0EA861', '#8B5CF6', '#3B82F6', '#F59E0B', '#EC4899'], borderWidth: 0 }],
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: '58%', plugins: { legend: { position: 'bottom' } } },
  });

  const ctx3 = document.getElementById('discountImpactChart').getContext('2d');
  if (state.charts.discImpact) state.charts.discImpact.destroy();
  state.charts.discImpact = new Chart(ctx3, {
    type: 'bar',
    data: {
      labels: data.discount_impact.map((d) => `${d.discount_pct}% Off`),
      datasets: [{ label: 'Conversion Rate (%)', data: data.discount_impact.map((d) => d.conversion_rate), backgroundColor: '#3B82F6', borderRadius: 8 }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 100, grid: { color: '#F3F4F6' } }, x: { grid: { display: false } } },
    },
  });
}

/* -------------------- 3. CUSTOMER ANALYSIS -------------------- */
async function loadCustomerAnalysis() {
  const k = document.getElementById('clusterSelect').value || 4;
  const segRes = await fetchJSON(`/api/segments?k=${k}`);

  document.getElementById('segmentCardsList').innerHTML = segRes.segments
    .map(
      (s) => `
      <div class="card seg-card" style="border-top-color:${s.color};">
        <div class="seg-card-top"><strong>${s.segment_name}</strong><span class="badge green">${s.share_pct}%</span></div>
        <div class="kpi-value" style="font-size:21px; margin:4px 0;">${s.customer_count} buyers</div>
        <div class="muted">${s.description}</div>
      </div>`
    )
    .join('');

  document.getElementById('segmentTableBody').innerHTML = segRes.segments
    .map(
      (s) => `
      <tr>
        <td><strong>${s.segment_name}</strong></td>
        <td>${s.customer_count}</td>
        <td>${s.avg_recency} days</td>
        <td>${s.avg_frequency} orders</td>
        <td><strong>$${s.avg_monetary.toLocaleString()}</strong></td>
      </tr>`
    )
    .join('');

  const ctx = document.getElementById('kmeansScatterChart').getContext('2d');
  if (state.charts.kmeans) state.charts.kmeans.destroy();
  state.charts.kmeans = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: segRes.segments.map((seg) => ({
        label: seg.segment_name,
        data: segRes.scatter_points.filter((p) => p.segment_name === seg.segment_name).map((p) => ({ x: p.recency, y: p.monetary })),
        backgroundColor: seg.color,
        pointRadius: 4.5,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 10 } } },
      scales: {
        x: { title: { display: true, text: 'Recency (Days Since Last Order)' }, grid: { color: '#F3F4F6' } },
        y: { title: { display: true, text: 'Total Spend ($)' }, grid: { color: '#F3F4F6' } },
      },
    },
  });
}

/* -------------------- 4. PRODUCT ANALYSIS -------------------- */
async function loadProductAnalysis() {
  const prodRes = await fetchJSON('/api/products');
  state.products = prodRes.products;

  const ctx1 = document.getElementById('categoryBarChart').getContext('2d');
  if (state.charts.catBar) state.charts.catBar.destroy();
  state.charts.catBar = new Chart(ctx1, {
    type: 'bar',
    data: {
      labels: prodRes.categories.map((c) => c.category),
      datasets: [{ label: 'Net Revenue ($)', data: prodRes.categories.map((c) => c.revenue), backgroundColor: ['#0EA861', '#8B5CF6', '#3B82F6', '#F59E0B', '#EC4899'], borderRadius: 8 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { grid: { color: '#F3F4F6' } }, y: { grid: { display: false } } } },
  });

  const top6 = prodRes.products.slice(0, 6);
  const ctx2 = document.getElementById('topProductsChart').getContext('2d');
  if (state.charts.topProds) state.charts.topProds.destroy();
  state.charts.topProds = new Chart(ctx2, {
    type: 'bar',
    data: {
      labels: top6.map((p) => p.product_name),
      datasets: [{ label: 'Revenue ($)', data: top6.map((p) => p.revenue), backgroundColor: '#8B5CF6', borderRadius: 8 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { grid: { color: '#F3F4F6' } }, y: { grid: { display: false } } } },
  });

  document.getElementById('productsTableBody').innerHTML = prodRes.products
    .map(
      (p) => `
      <tr>
        <td><strong>${p.product_name}</strong></td>
        <td>${p.category}</td>
        <td>$${p.avg_price.toFixed(0)}</td>
        <td>${p.units_sold.toLocaleString()}</td>
        <td><strong>$${p.revenue.toLocaleString()}</strong></td>
        <td>${p.conversion_rate}%</td>
        <td>★ ${p.avg_rating}</td>
        <td><button class="link-btn" onclick="openRecForProduct('${p.product_id}')">Suggest Similar →</button></td>
      </tr>`
    )
    .join('');
}

window.openRecForProduct = async function (pid) {
  state.recMode = 'product';
  navigateTo('recommendations');
  setTimeout(async () => {
    document.getElementById('recTargetSelect').value = pid;
    await runRecommendations();
  }, 120);
};

/* -------------------- 5. AI RECOMMENDATIONS -------------------- */
async function loadRecommendationsPage() {
  if (!state.products.length || !state.customers.length) {
    const [pRes, sRes] = await Promise.all([fetchJSON('/api/products'), fetchJSON('/api/segments?k=4')]);
    state.products = pRes.products;
    state.customers = sRes.sample_customers;
  }
  populateRecSelector();
  await runRecommendations();
}

function populateRecSelector() {
  const sel = document.getElementById('recTargetSelect');
  if (state.recMode === 'product') {
    sel.innerHTML = state.products.map((p) => `<option value="${p.product_id}">${p.product_name} — ${p.category}</option>`).join('');
  } else {
    sel.innerHTML = state.customers.map((c) => `<option value="${c.customer_id}">${c.customer_name} (${c.segment_name})</option>`).join('');
  }
}

async function runRecommendations() {
  const targetId = document.getElementById('recTargetSelect').value;
  if (!targetId) return;
  const res = await fetchJSON(`/api/recommendations?mode=${state.recMode}&target_id=${encodeURIComponent(targetId)}&top_n=6`);

  const banner = document.getElementById('recContextBanner');
  if (res.mode === 'product') {
    banner.innerHTML = `Top personalized recommendations for shoppers viewing <strong>${res.anchor_product.product_name}</strong> (${res.anchor_product.category})`;
  } else {
    banner.innerHTML = `Tailored picks for <strong>${res.customer.customer_name}</strong> (${res.customer.segment_name}) · Previous purchases: ${res.customer.purchased_history.join(', ')}`;
  }

  document.getElementById('recResultsList').innerHTML = res.recommendations
    .map(
      (r) => `
      <div class="rec-card-item">
        <div>
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
            <strong>${r.product_name}</strong>
            <span class="badge purple">${r.hybrid_score}% match</span>
          </div>
          <div class="muted" style="margin-top:4px;">${r.category} · $${r.avg_price.toFixed(0)} · ★ ${r.avg_rating}</div>
        </div>
        <div class="muted">${r.reason}</div>
      </div>`
    )
    .join('');
}

/* -------------------- 6. CHURN PREDICTION -------------------- */
async function loadChurnPage() {
  const data = await fetchJSON('/api/churn');
  const s = data.summary;
  document.getElementById('churnKpiStrip').innerHTML = `
    <div class="card"><div class="muted">High Churn Risk Buyers</div><div class="kpi-value" style="color:var(--coral);">${s.high_risk_count}</div><div class="muted">Immediate retention outreach needed</div></div>
    <div class="card"><div class="muted">Medium Risk Buyers</div><div class="kpi-value" style="color:var(--amber);">${s.medium_risk_count}</div><div class="muted">Monitor engagement cadence</div></div>
    <div class="card"><div class="muted">Low Risk Loyalists</div><div class="kpi-value" style="color:var(--green);">${s.low_risk_count}</div><div class="muted">Healthy repeat activity</div></div>
    <div class="card"><div class="muted">Revenue at Risk</div><div class="kpi-value">${fmtCurrency(s.revenue_at_risk)}</div><div class="muted">Historical value of high-risk buyers</div></div>
  `;

  const ctx = document.getElementById('churnRiskChart').getContext('2d');
  if (state.charts.churnDonut) state.charts.churnDonut.destroy();
  state.charts.churnDonut = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: data.distribution.map((d) => d.tier),
      datasets: [{ data: data.distribution.map((d) => d.count), backgroundColor: data.distribution.map((d) => d.color), borderWidth: 0 }],
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: '62%', plugins: { legend: { position: 'bottom' } } },
  });

  document.getElementById('churnWatchlistBody').innerHTML = data.watchlist
    .map((c) => {
      const cls = c.risk_tier === 'High Risk' ? 'coral' : c.risk_tier === 'Medium Risk' ? 'amber' : 'green';
      return `
        <tr>
          <td><strong>${c.customer_name}</strong><div class="muted">${c.country}</div></td>
          <td>${c.segment_name}</td>
          <td><span class="badge ${cls}">${c.churn_prob}%</span></td>
          <td>${c.driver}</td>
          <td>${c.action}</td>
          <td><button class="btn-outline btn-sm" onclick="triggerOffer('${c.customer_name}')">Send Offer</button></td>
        </tr>`;
    })
    .join('');
}

window.triggerOffer = function (name) {
  showToast(`Win-back retention offer queued for ${name}.`);
};

/* -------------------- 7. BASKET ANALYSIS -------------------- */
async function loadBasketPage() {
  const data = await fetchJSON('/api/basket');
  const top = data.top_pairs[0];
  document.getElementById('basketKpiStrip').innerHTML = `
    <div class="card"><div class="muted">Customer Shopping Baskets</div><div class="kpi-value">${data.total_baskets.toLocaleString()}</div><div class="muted">Analyzed purchase windows</div></div>
    <div class="card"><div class="muted">Multi-Item Baskets</div><div class="kpi-value">${data.multi_item_baskets.toLocaleString()}</div><div class="muted">Contains 2+ distinct products</div></div>
    <div class="card"><div class="muted">Strongest Bundle Lift</div><div class="kpi-value" style="color:var(--green);">${top ? top.lift + '×' : '--'}</div><div class="muted">${top ? top.item_a + ' + ' + top.item_b : ''}</div></div>
  `;

  document.getElementById('basketTableBody').innerHTML = data.top_pairs
    .map(
      (r) => `
      <tr>
        <td><strong>${r.item_a}</strong><div class="muted">${r.category_a}</div></td>
        <td><strong>${r.item_b}</strong><div class="muted">${r.category_b}</div></td>
        <td>${r.co_occurrences} orders</td>
        <td><span class="badge blue">${r.confidence_pct}%</span></td>
        <td><span class="badge green">${r.lift}× Lift</span></td>
        <td><strong>$${r.bundle_value.toLocaleString()}</strong></td>
      </tr>`
    )
    .join('');
}

/* -------------------- 8. SALES FORECASTING -------------------- */
async function loadForecastPage() {
  const horizon = document.getElementById('horizonSelect').value || 6;
  const res = await fetchJSON(`/api/forecast?horizon=${horizon}`);
  const totalPred = res.forecast.reduce((acc, f) => acc + f.predicted_revenue, 0);
  const totalOrders = res.forecast.reduce((acc, f) => acc + f.projected_orders, 0);

  document.getElementById('forecastKpiStrip').innerHTML = `
    <div class="card"><div class="muted">Projected ${horizon}-Month Revenue</div><div class="kpi-value">${fmtCurrency(totalPred)}</div><div class="muted">Combined forecasted sales</div></div>
    <div class="card"><div class="muted">Expected Growth Rate</div><div class="kpi-value" style="color:var(--green);">${fmtDelta(res.projected_growth_pct)}</div><div class="muted">vs trailing 3-month average</div></div>
    <div class="card"><div class="muted">Projected Orders</div><div class="kpi-value">${totalOrders.toLocaleString()}</div><div class="muted">Expected fulfilled volume</div></div>
  `;

  const ctx = document.getElementById('salesForecastChart').getContext('2d');
  if (state.charts.forecast) state.charts.forecast.destroy();
  const hist = res.historical;
  const fut = res.forecast;
  state.charts.forecast = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [...hist.map((h) => h.year_month), ...fut.map((f) => f.year_month)],
      datasets: [
        { label: 'Actual Revenue', data: [...hist.map((h) => h.actual_revenue), ...fut.map(() => null)], borderColor: '#0EA861', tension: 0.35, borderWidth: 2.3 },
        { label: 'Predicted Revenue', data: [...hist.slice(0, -1).map(() => null), hist[hist.length - 1].actual_revenue, ...fut.map((f) => f.predicted_revenue)], borderColor: '#8B5CF6', borderDash: [6, 4], tension: 0.35, borderWidth: 2.3 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom' } }, scales: { x: { grid: { display: false }, ticks: { maxTicksLimit: 10 } }, y: { grid: { color: '#F3F4F6' } } } },
  });

  document.getElementById('forecastTableBody').innerHTML = fut
    .map(
      (f) => `
      <tr>
        <td><strong>${f.year_month}</strong></td>
        <td><strong>${fmtCurrency(f.predicted_revenue)}</strong></td>
        <td class="muted">${fmtCurrency(f.lower_bound)}</td>
        <td class="muted">${fmtCurrency(f.upper_bound)}</td>
        <td>${f.projected_orders.toLocaleString()}</td>
      </tr>`
    )
    .join('');
}

/* -------------------- 9. INVENTORY INTELLIGENCE -------------------- */
async function loadInventoryPage() {
  const data = await fetchJSON('/api/inventory');
  state.inventoryItems = data.items;
  const c = data.counts;
  document.getElementById('inventoryKpiStrip').innerHTML = `
    <div class="card"><div class="muted">Critical Restock Alerts</div><div class="kpi-value" style="color:var(--coral);">${c['Critical']}</div><div class="muted">10 days or less remaining</div></div>
    <div class="card"><div class="muted">Low Stock Warnings</div><div class="kpi-value" style="color:var(--amber);">${c['Low Stock']}</div><div class="muted">11–22 days of coverage</div></div>
    <div class="card"><div class="muted">Optimal Stock</div><div class="kpi-value" style="color:var(--green);">${c['Optimal']}</div><div class="muted">Healthy inventory buffer</div></div>
    <div class="card"><div class="muted">Overstocked SKUs</div><div class="kpi-value" style="color:var(--blue);">${c['Overstock']}</div><div class="muted">Promotion candidates</div></div>
  `;
  renderInventoryTable();
}

function renderInventoryTable() {
  const filter = document.getElementById('inventoryStatusFilter').value || 'All';
  const rows = filter === 'All' ? state.inventoryItems : state.inventoryItems.filter((i) => i.status === filter);
  document.getElementById('inventoryTableBody').innerHTML = rows
    .map((item) => {
      const cls = item.status === 'Critical' ? 'coral' : item.status === 'Low Stock' ? 'amber' : item.status === 'Optimal' ? 'green' : 'blue';
      return `
        <tr>
          <td><strong>${item.product_name}</strong></td>
          <td>${item.category}</td>
          <td>${item.current_stock} units</td>
          <td>${item.sold_last_30d} units</td>
          <td><strong>${item.predicted_next_30d} units</strong></td>
          <td>${item.days_remaining} days</td>
          <td><span class="badge ${cls}">${item.status}</span></td>
          <td><button class="btn-outline btn-sm" onclick="restockItem('${item.product_id}', '${item.product_name}')">Restock +25</button></td>
        </tr>`;
    })
    .join('');
}

window.restockItem = async function (pid, name) {
  await fetchJSON(`/api/inventory/restock?product_id=${encodeURIComponent(pid)}&units=25`, { method: 'POST' });
  showToast(`Added +25 units to ${name}.`);
  await loadInventoryPage();
};

/* -------------------- 10. BUSINESS INSIGHTS -------------------- */
async function loadInsightsPage() {
  const data = await fetchJSON('/api/insights');
  document.getElementById('businessInsightsGrid').innerHTML = data.insights
    .map((ins) => {
      const cls = ins.priority === 'Urgent' ? 'coral' : ins.priority === 'High Impact' ? 'amber' : ins.priority === 'Quick Win' ? 'green' : 'purple';
      return `
        <div class="card insight-card">
          <div>
            <div class="insight-top">
              <span class="badge blue">${ins.category}</span>
              <span class="badge ${cls}">${ins.priority}</span>
            </div>
            <h3>${ins.title}</h3>
            <p class="muted" style="margin-top:6px;">${ins.detail}</p>
          </div>
          <div>
            <button class="link-btn" onclick="navigateTo('${ins.target_page}')">${ins.action_label} →</button>
          </div>
        </div>`;
    })
    .join('');

  document.getElementById('aiTrendsGrid').innerHTML = data.ai_trends
    .map(
      (t) => `
      <div class="card trend-card">
        <span class="badge green">${t.tag} · Score ${t.growth_score}</span>
        <h3>${t.title}</h3>
        <p class="muted">${t.summary}</p>
        <div class="impact">${t.impact}</div>
      </div>`
    )
    .join('');
}

/* -------------------- INIT & MODALS -------------------- */
async function init() {
  document.querySelectorAll('.nav-item[data-page]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.dataset.page));
  });

  document.getElementById('sidebarToggle').addEventListener('click', () => {
    document.getElementById('appShell').classList.toggle('collapsed');
  });

  document.getElementById('notifBtn').addEventListener('click', () => {
    document.getElementById('notifPopover').classList.toggle('hidden');
  });

  document.getElementById('overviewPeriodSelect').addEventListener('change', (e) => loadOverview(e.target.value));
  document.getElementById('buyerPeriodSelect').addEventListener('change', (e) => loadOverview(e.target.value));
  document.getElementById('clusterSelect').addEventListener('change', loadCustomerAnalysis);
  document.getElementById('horizonSelect').addEventListener('change', loadForecastPage);
  document.getElementById('inventoryStatusFilter').addEventListener('change', renderInventoryTable);
  document.getElementById('refreshInsightsBtn').addEventListener('click', () => {
    loadInsightsPage();
    showToast('AI business insights refreshed.');
  });

  // Search box filters across products/orders -> jump to Product Analysis or Recommendations
  document.getElementById('globalSearch').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && e.target.value.trim()) {
      navigateTo('products');
      showToast(`Showing products matching "${e.target.value.trim()}"`);
    }
  });

  // Recommendation mode toggle
  document.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.recMode = btn.dataset.recMode;
      document.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      populateRecSelector();
      runRecommendations();
    });
  });
  document.getElementById('runRecBtn').addEventListener('click', runRecommendations);
  document.getElementById('recTargetSelect').addEventListener('change', runRecommendations);

  // New Order Modal
  const orderModal = document.getElementById('orderModal');
  document.getElementById('openNewOrderBtn').addEventListener('click', async () => {
    if (!state.products.length) {
      const pRes = await fetchJSON('/api/products');
      state.products = pRes.products;
    }
    document.getElementById('modalProductSelect').innerHTML = state.products
      .map((p) => `<option value="${p.product_id}">${p.product_name} ($${p.avg_price.toFixed(0)})</option>`)
      .join('');
    orderModal.classList.remove('hidden');
  });
  document.getElementById('closeOrderModal').addEventListener('click', () => orderModal.classList.add('hidden'));
  document.getElementById('cancelOrderModal').addEventListener('click', () => orderModal.classList.add('hidden'));

  document.getElementById('newOrderForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const body = {
      customer_name: fd.get('customer_name'),
      country: fd.get('country'),
      gender: fd.get('gender'),
      product_id: fd.get('product_id'),
      quantity: Number(fd.get('quantity')),
      discount_pct: Number(fd.get('discount_pct')),
    };
    const res = await fetchJSON('/api/orders', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    orderModal.classList.add('hidden');
    e.target.reset();
    showToast(`Order #${res.order.order_id} placed ($${res.order.total_amount})!`);
    if (state.activePage === 'overview') loadOverview();
  });

  // Help Modal
  const helpModal = document.getElementById('helpModal');
  document.getElementById('helpBtn').addEventListener('click', () => helpModal.classList.remove('hidden'));
  document.getElementById('closeHelpModal').addEventListener('click', () => helpModal.classList.add('hidden'));

  await loadOverview('yearly');
}

document.addEventListener('DOMContentLoaded', init);
