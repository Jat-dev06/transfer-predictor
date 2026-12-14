// Club crest helper — <img> with initials-badge fallback from /api/crest
function crest(name, cls) {
  const n = String(name || '').trim();
  if (!n) return '';
  const ini = n.split(/\s+/).slice(0, 2).map(w => w[0]).join('').toUpperCase();
  return `<img class="crest ${cls || ''}" src="/api/crest?name=${encodeURIComponent(n)}" alt="" title="${n}"
    onerror="this.outerHTML='<span class=\\'crest crest-fb\\'>${ini}</span>'">`;
}
