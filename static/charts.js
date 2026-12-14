// Shared Chart.js theme: Sora font, theme-matched tooltips, gradient fills, rounded bars
(function () {
  if (typeof Chart === 'undefined') return;
  const fam = "'Sora','Segoe UI',system-ui,sans-serif";
  Chart.defaults.font.family = fam;
  Chart.defaults.font.weight = 500;

  function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
  function hexA(hex, a) {
    const h = hex.replace('#', '');
    const f = h.length === 3 ? h.split('').map(c => c + c).join('') : h;
    const n = parseInt(f, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
  // vertical gradient fill inside the chart area
  window.gradFill = function (ctx, hex, a1 = 0.38, a2 = 0.02) {
    const area = ctx.chart.chartArea;
    if (!area) return hexA(hex, a1);
    const g = ctx.chart.ctx.createLinearGradient(0, area.top, 0, area.bottom);
    g.addColorStop(0, hexA(hex, a1)); g.addColorStop(1, hexA(hex, a2));
    return g;
  };
  window.chartTheme = function () {
    return { text: css('--muted'), grid: css('--border'), accent: css('--accent'),
             blue: '#4c8dff', amber: '#d29922', red: '#cf222e' };
  };
  // themed tooltip, applied everywhere
  const tip = {
    backgroundColor: 'rgba(10,14,21,.94)', borderColor: 'rgba(255,255,255,.12)', borderWidth: 1,
    padding: 10, cornerRadius: 10, boxPadding: 5, titleMarginBottom: 6,
    titleFont: { family: fam, weight: '700', size: 12 }, bodyFont: { family: fam, size: 12 }
  };
  Chart.defaults.plugins.tooltip = Object.assign({}, Chart.defaults.plugins.tooltip, tip);
  window.chartBarStyle = function (hex) {
    return { borderRadius: 7, maxBarThickness: 28, backgroundColor: (c) => gradFill(c, hex, 0.85, 0.45) };
  };
})();
