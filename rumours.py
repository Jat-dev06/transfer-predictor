"""Live transfer rumours from Sky Sports' Transfer Centre, matched to our dataset.

fetch_rumours() -> [{headline, body, time, players: [{name, pid}]}]
Player matching: exact full names + unique long surnames from data/real_players.csv.
Cached in memory for 10 minutes.
"""
import re
import time
import unicodedata
import urllib.request

URL = "https://www.skysports.com/transfer-centre"
_cache = {"t": 0, "items": []}
TTL = 600

KEYWORDS = ["want", "target", "move", "deal", "interested", "bid", "offer",
            "signing", "keen", "talks", "loan", "fee", "agree", "transfer"]

_CLUB_AFFIXES = {
    "fc", "afc", "cf", "sc", "ac", "as", "ss", "sv", "tsg", "vfb", "vfl",
    "fsv", "rb", "rc", "rcd", "ud", "sd", "cd", "ca", "fk", "nk", "hnk",
    "sk", "bk", "if", "ik", "ff", "fcv", "ssc", "us", "ogc", "osc",
}

def _norm_ascii(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")

def _norm(s):
    return _norm_ascii(s).lower()

def _club_aliases(club):
    norm_c = _norm(club).strip()
    if not norm_c:
        return set()
    aliases = {norm_c}
    tokens = norm_c.split()
    core = [t for t in tokens if t not in _CLUB_AFFIXES]
    if core:
        joined = " ".join(core)
        if len(joined) >= 4:
            aliases.add(joined)
    return aliases

def _has_word(phrase, low):
    return phrase in low and bool(re.search(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", low))

def _has_capitalized_word(word, norm_cased, norm_low):
    if word not in norm_low:
        return False
    for m in re.finditer(rf"(?<![\w-]){re.escape(word)}(?![\w-])", norm_low):
        if norm_cased[m.start()].isupper():
            return True
    return False

def _mask_phrases(norm_cased, phrases):
    masked = norm_cased
    for p in sorted({ _norm(x) for x in phrases if x }, key=len, reverse=True):
        masked = re.sub(
            rf"(?<![\w-]){re.escape(p)}(?![\w-])",
            lambda m: " " * len(m.group(0)),
            masked,
            flags=re.IGNORECASE,
        )
    return masked

def _name_index(df):
    idx = {}
    norm = _norm
    # full names
    for _, r in df.iterrows():
        idx[norm(r["name"])] = int(r["player_id"])
    # unique surnames (len >= 5) -> also "F. Surname" style is rare; keep simple
    sur = df["name"].astype(str).str.strip().str.split().str[-1]
    cnt = sur.value_counts()
    for surname in cnt[(cnt == 1) & (sur.str.len() >= 5)].index:
        norm_s = norm(surname)
        if norm_s not in idx:
            row = df[sur == surname].iloc[0]
            idx[norm_s] = int(row["player_id"])
    return idx

# module-level coach index built by app.py from the Coach Radar
COACH_INDEX = {}
COACH_AMBIGUOUS = {}   # surname -> [candidate entries] when several managers share it

def _match_coaches(text, coach_index, ambiguous=None, matched_players=None):
    norm_cased = _norm_ascii(text)
    low = norm_cased.lower()
    hits = {}  # keyed by canonical manager name to avoid duplicates

    # 1. Full coach names ("First Last")
    for name, c in sorted(coach_index.items(), key=lambda kv: -len(kv[0])):
        if " " in name and c["name"] not in hits and _has_word(name, low):
            hits[c["name"]] = c

    # Mask matched player full names and matched coach full names before surname matching
    masked_phrases = [p["name"] for p in (matched_players or [])] + [c["name"] for c in hits.values()]
    masked_cased = _mask_phrases(norm_cased, masked_phrases)
    masked_low = masked_cased.lower()

    # 2. Unique surnames (single-word keys in coach_index)
    for name, c in coach_index.items():
        if " " in name or c["name"] in hits:
            continue
        if _has_capitalized_word(name, masked_cased, masked_low):
            hits[c["name"]] = c

    # 3. Ambiguous surnames resolved via club context
    if ambiguous:
        for surname, cands in ambiguous.items():
            if not _has_capitalized_word(surname, masked_cased, masked_low):
                continue
            with_club = [
                c for c in cands
                if c["name"] not in hits and any(_has_word(alias, low) for alias in _club_aliases(c.get("club", "")))
            ]
            if len(with_club) == 1:   # club context resolves it — otherwise stay silent
                hits[with_club[0]["name"]] = with_club[0]

    return sorted(hits.values(), key=lambda c: -len(c["name"]))

def _match_players(text, name_index, players_df):
    low = _norm(text)
    hits = {}
    for name, pid in name_index.items():
        if " " not in name:  # full names only — surname-only matches cause false positives
            continue
        if _has_word(name, low):
            hits[pid] = name
    out = []
    df_idx = players_df.set_index("player_id")
    for pid, name in hits.items():
        if pid in df_idx.index:
            r = df_idx.loc[pid]
            out.append({"name": r["name"], "pid": int(pid), "season": int(r["season"]),
                        "position": r["position"], "league": r["league"]})
    return sorted(out, key=lambda p: -len(p["name"]))

def fetch_rumours(players_df):
    if time.time() - _cache["t"] < TTL:
        return _cache["items"]
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        blobs = re.findall(r'"headline":\s*"(.*?)",\s*"url".*?"articleBody":\s*"(.*?)"(?:,\s*"publisher")', html, re.S)
        times = re.findall(r'"headline":\s*"(.*?)",\s*"url".*?"datePublished":\s*"(.*?)"', html, re.S)
        tmap = dict(times)
        items = []
        for headline, body in blobs:
            headline = headline.encode().decode("unicode_escape", "ignore")
            body = body.encode().decode("unicode_escape", "ignore")
            body = re.sub(r"\\'", "'", body)
            if len(body) < 40 or len(body) > 900:
                continue
            if headline.startswith("Transfer Centre LIVE!"):
                continue
            if not any(k in body.lower() for k in KEYWORDS):
                continue
            text = headline + " " + body
            matched = _match_players(text, NAME_INDEX, players_df)
            coaches = _match_coaches(text, COACH_INDEX, COACH_AMBIGUOUS, matched_players=matched)
            if not matched and not coaches:
                continue
            items.append({"headline": headline, "body": body.strip(), "time": tmap.get(headline, ""),
                          "players": matched[:4], "coaches": coaches[:3]})
        _cache.update(t=time.time(), items=items[:12])
    except Exception as e:
        _cache["items"] = _cache.get("items") or []
        _cache["error"] = str(e)
    return _cache["items"]

# module-level index built by app.py
NAME_INDEX = {}
