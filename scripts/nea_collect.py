"""Archive NEA weather radar frames from the data.gov.sg real-time API. Standard library only.

  python scripts/nea_collect.py run [--budget SECONDS]   one pass: newest frames, then gaps/backfill
  python scripts/nea_collect.py status                   frames per day, latest frame, all gaps
  python scripts/nea_collect.py selftest

Archive goes to %NEA_DATA_DIR% (default ~/rainy-day-data/nea, outside the OneDrive-synced repo).
Optional API key is read from %DATA_GOV_SG_API_KEY%.
API spec: https://data.gov.sg/datasets/d_418e9ac3414fd927b7405631e0a7bc82/view
"""
import datetime as dt
import json
import logging
import logging.handlers
import msvcrt
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api-open.data.gov.sg/v2/real-time/api"
SPEC = "https://api-open.data.gov.sg/v1/public/api/datasets/d_418e9ac3414fd927b7405631e0a7bc82/poll-download"
RANGES = ("70km", "240km")
SGT = dt.timezone(dt.timedelta(hours=8))
DATA = Path(os.environ.get("NEA_DATA_DIR") or Path.home() / "rainy-day-data" / "nea") / "radar"
LOGS = Path(__file__).resolve().parent.parent / "logs"
KEY = os.environ.get("DATA_GOV_SG_API_KEY")
# Published limit for the v2 real-time API: 6 calls per 10 s without a key, 12 with a dev key.
MIN_GAP = 1.0 if KEY else 2.0
RELIST_AFTER = dt.timedelta(hours=6)   # re-list a day that still has gaps this often
CLOSE_AFTER = dt.timedelta(hours=48)   # after this, remaining gaps are treated as permanent
PNG_SIG = b"\x89PNG\r\n\x1a\n"
log = logging.getLogger("nea")
_last_call = 0.0


class Unavailable(Exception):
    pass


def api(path, **params):
    """GET one API page. Returns the `data` object, or None for 'Data not found'."""
    global _last_call
    url = f"{API}{path}?{urllib.parse.urlencode({k: v for k, v in params.items() if v})}"
    headers = {"User-Agent": "python-urllib", **({"x-api-key": KEY} if KEY else {})}
    for attempt in range(5):
        time.sleep(max(0.0, _last_call + MIN_GAP - time.monotonic()))
        _last_call = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                status, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, body = e.code, e.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log.warning("network error on %s (try %d): %s", path, attempt + 1, e)
            time.sleep(2 ** attempt * 2)
            continue
        try:
            j = json.loads(body)
        except ValueError:
            j = {}
        if status == 200 and j.get("code") == 0:
            return j["data"]
        if status == 404 or j.get("code") == 17:
            return None
        if status == 429 or j.get("code") == 24:  # rate limited: the window is 10 s
            log.warning("rate limited on %s, waiting 11 s", path)
            time.sleep(11)
            continue
        log.warning("API error on %s (try %d): HTTP %s %s", path, attempt + 1, status, j.get("errorMsg", ""))
        time.sleep(2 ** attempt * 2)
    raise Unavailable(f"gave up on {path} {params.get('date', '')}")


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)  # a file under its final name is always complete


def load(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return default


def parse_ts(s):
    return dt.datetime.fromisoformat(s).astimezone(SGT)  # also rejects anything that is not a timestamp


def png_path(rng, ts):
    # e.g. 70km_20261126T184500+0800.png : local time plus offset, so UTC is recoverable
    return DATA / rng / "png" / f"{ts:%Y/%m/%d}" / f"{rng}_{ts:%Y%m%dT%H%M%S%z}.png"


def meta_path(rng, day):
    return DATA / rng / "meta" / f"{day}.json"


def fetch_png(url, dest):
    if urllib.parse.urlsplit(url).scheme != "https":
        raise Unavailable("non-https image URL")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body, want = r.read(), r.headers.get("Content-Length")
            if not body.startswith(PNG_SIG) or (want and int(want) != len(body)):
                raise Unavailable("truncated or non-PNG body")
            write_atomic(dest, body)  # bytes exactly as received
            return True
        except (urllib.error.URLError, TimeoutError, ConnectionError, Unavailable) as e:
            log.warning("download failed %s (try %d): %s", dest.name, attempt + 1, e)
            time.sleep(2 ** attempt)
    return False


def save_page(rng, data):
    """Store metadata for every record on the page and download PNGs not yet on disk."""
    by_day, todo = {}, []
    for rec in data.get("records") or []:
        ts = parse_ts(rec["timestamp"])
        url = rec["image"]["url"]
        # Keep the record as received, minus the presigned query string (a credential that expires in 20 min).
        kept = {**rec, "image": {**rec["image"], "url": url.split("?")[0]}}
        by_day.setdefault(ts.date().isoformat(), {})[rec["timestamp"]] = kept
        if not png_path(rng, ts).exists():  # idempotent: decided by the frame's own timestamp
            todo.append((url, png_path(rng, ts)))
    for day, recs in by_day.items():
        meta = load(meta_path(rng, day), {"records": {}})
        meta.update({k: data.get(k) for k in ("projection", "boundaryBox")})
        if not recs.keys() <= meta["records"].keys():
            meta["records"].update(recs)
            write_atomic(meta_path(rng, day), json.dumps(meta, indent=1).encode())
    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(lambda a: fetch_png(*a), todo))


def list_day(rng, day):
    """Page through one whole day. Returns frames downloaded, or None if the API has no data for that day."""
    new, token = 0, None
    for _ in range(40):  # 12 pages of 25 expected
        data = api(f"/weather-radar-images/{rng}", date=day, paginationToken=token)
        if data is None:
            return None if token is None else new
        new += save_page(rng, data)  # download now: URLs expire about 20 minutes after listing
        token = data.get("paginationToken")
        if not token:
            break
    return new


def have(rng, day):
    d = DATA / rng / "png" / f"{day:%Y/%m/%d}"
    return {p.name for p in d.glob("*.png")} if d.is_dir() else set()


def missing(rng, day, now):
    """5-minute slots of `day` (a date) with no PNG on disk. Today only counts slots up to 15 min ago."""
    start = dt.datetime.combine(day, dt.time(), SGT)
    got = have(rng, day)
    slots = (start + dt.timedelta(minutes=5 * i) for i in range(288))
    return [s for s in slots if s <= now - dt.timedelta(minutes=15) and png_path(rng, s).name not in got]


def spans(slots):
    """[00:00, 00:05, 00:20] -> '00:00-00:05, 00:20'"""
    out = []
    for s in slots:
        if out and s - out[-1][1] == dt.timedelta(minutes=5):
            out[-1][1] = s
        else:
            out.append([s, s])
    return ", ".join(f"{a:%H:%M}" if a == b else f"{a:%H:%M}-{b:%H:%M}" for a, b in out)


def collect(rng, state, deadline):
    now = dt.datetime.now(SGT)
    st = state.setdefault(rng, {"floor": None, "days": {}})
    data = api(f"/weather-radar-images/{rng}", date=now.date().isoformat())  # newest 25 frames (about 2 hours)
    new = save_page(rng, data) if data else 0
    log.info("%s: %d new frame(s) from the latest page", rng, new)

    # Walk back from today: fill gaps and backfill until the time budget runs out.
    day, empty_run = now.date(), 0
    floor = dt.date.fromisoformat(st["floor"]) if st["floor"] else None
    while (floor is None or day >= floor) and empty_run < 7:
        key = day.isoformat()
        info = st["days"].setdefault(key, {"listed_at": None, "closed": False})
        if not info["closed"]:
            gaps = missing(rng, day, now)
            listed = info["listed_at"] and dt.datetime.fromisoformat(info["listed_at"])
            if gaps and (not listed or now - listed > RELIST_AFTER):
                if time.monotonic() > deadline:
                    log.info("%s: time budget used up at %s, continuing next run", rng, key)
                    return
                got = list_day(rng, key)
                info["listed_at"] = now.isoformat(timespec="seconds")
                info["empty"] = got is None  # the API itself said "no data", not merely nothing on disk
                gaps = missing(rng, day, now)
                log.info("%s: listed %s, %s new, %d slot(s) still missing%s", rng, key,
                         "no data" if got is None else got, len(gaps), f" ({spans(gaps)})" if 0 < len(gaps) < 288 else "")
            day_end = dt.datetime.combine(day, dt.time(), SGT) + dt.timedelta(days=1)
            # Close a finished day when it is complete, or when a listing made 48 h after it ended still had gaps
            # that the API never listed. A frame it did list but we failed to download keeps the day open.
            listed_recs = load(meta_path(rng, key), {"records": {}})["records"]
            ours = any(g.isoformat() in listed_recs for g in gaps)
            if now >= day_end and (not gaps or (not ours and info["listed_at"]
                                                and parse_ts(info["listed_at"]) >= day_end + CLOSE_AFTER)):
                info["closed"] = True
            save_state(state)
        empty_run = empty_run + 1 if info.get("empty") else 0
        day -= dt.timedelta(days=1)
    if floor is None:  # seven days in a row with no data at the API: its history starts after them
        st["floor"] = (day + dt.timedelta(days=empty_run + 1)).isoformat()
        for k in [k for k in st["days"] if k < st["floor"]]:
            del st["days"][k]
        save_state(state)
        log.info("%s: backfill reached the start of the API's history, %s", rng, st["floor"])


def save_state(state):
    write_atomic(DATA / "state.json", json.dumps(state, indent=1).encode())


def run(budget):
    DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    h = logging.handlers.RotatingFileHandler(LOGS / "nea_collect.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[h, logging.StreamHandler()] if sys.stderr else [h])
    lock = open(DATA / "collector.lock", "a+")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)  # released by Windows even if this process dies
    except OSError:
        log.info("another run holds the lock, exiting")
        return 0
    deadline, failed = time.monotonic() + budget, False
    log.info("run start (api key: %s)", "yes" if KEY else "no")
    spec = DATA / "api_spec_with_colour_legend.json"
    try:
        if not spec.exists():  # the colour legend lives in the spec's description; saved once, as received
            with urllib.request.urlopen(api_spec_url(), timeout=60) as r:
                write_atomic(spec, r.read())
    except Exception as e:
        log.warning("could not save the API spec: %s", e)
    state = load(DATA / "state.json", {})
    for i, rng in enumerate(RANGES):
        try:  # split the remaining budget so one range's backfill cannot starve the other
            collect(rng, state, time.monotonic() + max(0.0, deadline - time.monotonic()) / (len(RANGES) - i))
        except Exception:  # one range failing must not stop the other; the next run resumes from disk
            failed = True
            log.exception("%s: run aborted", rng)
    now = dt.datetime.now(SGT)
    for rng in RANGES:
        days = sorted(state.get(rng, {}).get("days", {}))
        gaps = {d: missing(rng, dt.date.fromisoformat(d), now) for d in days if have(rng, dt.date.fromisoformat(d))}
        recent = "; ".join(f"{d} {spans(g)}" for d, g in gaps.items() if g and d >= (now.date() - dt.timedelta(days=1)).isoformat())
        log.info("%s gaps: %d slot(s) missing over %d day(s) with data. last 2 days: %s", rng,
                 sum(map(len, gaps.values())), sum(1 for g in gaps.values() if g), recent or "none")
    log.info("run end")
    return 1 if failed else 0


def api_spec_url():
    req = urllib.request.Request(SPEC, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["data"]["url"]


def status():
    now = dt.datetime.now(SGT)
    state = load(DATA / "state.json", {})
    print(f"archive: {DATA}\nnow:     {now:%Y-%m-%d %H:%M} SGT\n")
    for rng in RANGES:
        st = state.get(rng, {"floor": None, "days": {}})
        names = sorted(p.name for p in (DATA / rng / "png").rglob("*.png")) if (DATA / rng).is_dir() else []
        size = sum(p.stat().st_size for p in (DATA / rng).rglob("*") if p.is_file()) if names else 0
        print(f"== {rng}: {len(names)} frames, {size/1e6:.1f} MB on disk")
        if not names:
            continue
        first = dt.datetime.strptime(names[0].split("_")[1][:8], "%Y%m%d").date()
        print(f"   latest frame: {names[-1]}   API history starts: {st['floor'] or 'not reached yet'}")
        print("   day         frames  missing")
        day = first
        while day <= now.date():
            n, gaps = len(have(rng, day)), missing(rng, day, now)
            info = st["days"].get(day.isoformat(), {})
            listed = set(load(meta_path(rng, day), {"records": {}})["records"])
            failed = [g for g in gaps if g.isoformat() in listed]
            why = ""
            if gaps:
                why = ("day not listed yet (backfill pending)" if not info.get("listed_at") and n == 0 else
                       f"{spans(gaps)}  [{len(gaps) - len(failed)} not offered by API, {len(failed)} listed but not downloaded"
                       f"{'; closed, permanent' if info.get('closed') else '; will retry'}]")
            print(f"   {day}  {n:>4}/288  {why}")
            day += dt.timedelta(days=1)
        print()


def selftest():
    t = dt.datetime(2026, 11, 26, 18, 45, tzinfo=SGT)
    assert parse_ts("2026-11-26T10:45:00+00:00") == t
    assert png_path("70km", t).name == "70km_20261126T184500+0800.png"
    assert dt.datetime.strptime(png_path("70km", t).name[5:-4], "%Y%m%dT%H%M%S%z").astimezone(dt.timezone.utc).hour == 10
    m = dt.timedelta(minutes=5)
    assert spans([t, t + m, t + 4 * m]) == "18:45-18:50, 19:05"
    assert len(missing("no-such-range", t.date(), t + dt.timedelta(days=2))) == 288
    assert len(missing("no-such-range", t.date(), t)) == 18 * 12 + 9 - 2  # slots up to 18:30 only
    # collect() with a fake API: one day of history, one frame whose download fails.
    import tempfile
    global DATA, api, fetch_png
    real = DATA, api, fetch_png
    old = t.now(SGT).date() - dt.timedelta(days=5)
    start = dt.datetime.combine(old, dt.time(), SGT)
    page = {"records": [{"timestamp": (start + i * m).isoformat(), "image": {"url": f"https://x/{i}?sig"}} for i in range(288)]}
    broken = True
    try:
        with tempfile.TemporaryDirectory() as tmp:
            DATA = Path(tmp)
            api = lambda path, date=None, paginationToken=None: page if date == old.isoformat() else None
            fetch_png = lambda url, dest: not (broken and "/7?" in url) and (write_atomic(dest, PNG_SIG) or True)
            state = {}
            collect("t", state, time.monotonic() + 60)
            day = state["t"]["days"][old.isoformat()]
            assert state["t"]["floor"] == old.isoformat(), state["t"]["floor"]  # found via the API's "no data", 7 days running
            assert len(have("t", old)) == 287 and not day["closed"]  # our failed download must not become a permanent gap
            broken, day["listed_at"] = False, None
            collect("t", state, time.monotonic() + 60)
            assert len(have("t", old)) == 288 and day["closed"]
    finally:
        DATA, api, fetch_png = real
    print("selftest ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        budget = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 210
        sys.exit(run(budget))
    {"status": status, "selftest": selftest}[cmd]()
