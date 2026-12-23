"""Pinnacle CS2 odds from OddsPapi (free plan: 250 requests/month, 5 s cooldown on historical-odds).

Key: ODDSPAPI_KEY environment variable, or the file .oddspapi_key (gitignored). Every response is cached in data/odds/cache/, so reruns are free.
    python3 src/odds.py fixtures 2026-07-01 2026-10-03   # list CS2 fixtures (1 request per window)
    python3 src/odds.py fetch 200                        # historical odds for up to N matched fixtures
    python3 src/odds.py books bet365,1xbet               # the same fixtures at up to 3 other bookmakers
"""
import gzip, hashlib, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/odds/cache"
API = "https://api.oddspapi.io/v4/"
CS2 = 17
WINNER, MAP1 = "171", "1747"  # series winner, first map winner (outcome ids: 171/172 and 1747/1748)
_last = [0.0]


def get(endpoint, **params):
    """Cached GET. The cache key never includes the API key."""
    q = urllib.parse.urlencode(sorted(params.items()))
    f = CACHE / (hashlib.sha1(f"{endpoint}?{q}".encode()).hexdigest() + ".json")
    if f.exists():
        return json.loads(f.read_text())
    time.sleep(max(0, 5.5 - (time.time() - _last[0])))
    kf = ROOT / ".oddspapi_key"
    key = os.environ.get("ODDSPAPI_KEY") or (kf.read_text().strip() if kf.exists() else None)
    if not key:
        raise SystemExit("OddsPapi key missing: set ODDSPAPI_KEY or put the key in .oddspapi_key (gitignored)")
    url = API + endpoint + "?" + urllib.parse.urlencode({**params, "apiKey": key})
    req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "CounterPredictor/0.1 (research)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise RuntimeError(f"{endpoint} HTTP {e.code}: {e.read()[:200]!r}") from None
        body = b"null"  # cache 'no odds' too, so we never pay for it twice
    _last[0] = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(body)
    return json.loads(body)


def fixtures(start, end):
    return get("fixtures", sportId=CS2, **{"from": start, "to": end}) or []


def history(fixture_id, bookmakers="pinnacle"):
    """Price history; `bookmakers` is up to 3 comma-separated slugs (polymarket alone needs an outcomeId)."""
    return get("historical-odds", fixtureId=fixture_id, bookmakers=bookmakers)


def closing(hist, market, before, book="pinnacle"):
    """No-vig P(participant1) at `book` from the last prices created before `before` (UTC ISO string)."""
    try:
        outs = hist["bookmakers"][book]["markets"][market]["outcomes"]
    except (TypeError, KeyError):
        return None
    o1, o2 = sorted(outs, key=int)
    # Both prices from the same snapshot (the last one before `before` where both outcomes were quoted).
    p1 = {e["createdAt"]: e["price"] for e in outs[o1]["players"]["0"] if e["createdAt"] < before and (e["price"] or 0) > 1}
    p2 = {e["createdAt"]: e["price"] for e in outs[o2]["players"]["0"] if e["createdAt"] < before and (e["price"] or 0) > 1}
    common = sorted(set(p1) & set(p2))
    if not common:
        return None
    last = [p1[common[-1]], p2[common[-1]]]
    i1, i2 = 1 / last[0], 1 / last[1]
    return i1 / (i1 + i2)


def matched_ids():
    """OddsPapi fixture ids already matched to Kaggle series (data/odds/matched_*.csv)."""
    import pandas as pd
    files = [ROOT / "data/odds/matched_fixtures.csv", ROOT / "data/odds/matched_extra_ok.csv"]
    files = [f for f in files if f.exists()]
    if not files:
        raise SystemExit("no data/odds/matched_fixtures.csv yet: match OddsPapi fixtures to Kaggle series first")
    return pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("match_id").fixtureId


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"]:  # Pinnacle history for the first N matched fixtures (cached ones cost nothing)
        ids = list(matched_ids())[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
        for i, fid in enumerate(ids):
            history(fid)
            if i % 25 == 0:
                print(i, "/", len(ids), flush=True)
    elif sys.argv[1:2] == ["fixtures"] and len(sys.argv) == 4:
        f = fixtures(sys.argv[2], sys.argv[3])
        print(len(f), "fixtures", sum(x.get("statusId") is not None for x in f), "with status")
    elif sys.argv[1:2] == ["books"] and len(sys.argv) == 3:  # other bookmakers for the already matched fixtures
        ids = matched_ids()
        for i, fid in enumerate(ids):
            history(fid, sys.argv[2])
            if i % 25 == 0:
                print(i, "/", len(ids), flush=True)
    else:
        raise SystemExit(__doc__)
