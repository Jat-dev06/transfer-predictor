// Club crest helper — <img> with initials-badge fallback from /api/crest
function crest(name, cls) {
  const n = String(name || '').trim();
  if (!n) return '';
  const ini = n.split(/\s+/).slice(0, 2).map(w => w[0]).join('').toUpperCase();
  return `<img class="crest ${cls || ''}" src="/api/crest?name=${encodeURIComponent(n)}" alt="" title="${n}"
    onerror="this.outerHTML='<span class=\\'crest crest-fb\\'>${ini}</span>'">`;
}

// Position chip — color-coded GK/DEF/MID/FW
function posChip(pos) {
  const p = String(pos || '');
  let k = 'fw';
  if (/goal/i.test(p)) k = 'gk';
  else if (/back|defen/i.test(p)) k = 'def';
  else if (/mid/i.test(p)) k = 'mid';
  const abbr = k.toUpperCase();
  return `<span class="poschip ${k}" title="${p}">${abbr}</span>`;
}

// League pill — deterministic hue dot + label
function leaguePill(lg) {
  const l = String(lg || 'Other');
  let h = 0;
  for (let i = 0; i < l.length; i++) h = (h * 31 + l.charCodeAt(i)) % 360;
  return `<span class="lgpill" style="--h:${h}"><i></i>${l}</span>`;
}
