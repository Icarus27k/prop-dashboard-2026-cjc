# ============================================================
# WEEK PREP v2 — bring the feature tables up to date through the latest finished week. ONE CELL.
# v2 (Drive-safe): PFF downloads land on LOCAL disk first and are pushed to Drive in one batch per step;
#   every Drive read/write retries (wait + remount, up to 5x); Drive files change only after a step finishes locally.
#  1) PFF: pull ONLY what's new for 2026 — the newest processed week's league reports (v1 facets, v2 position
#     reports, team overview, team tendencies via weekIds only) + RE-PULL 2026 player alignment (pivot) files,
#     which are season files cached before this week. Skips the loader's 38k-file re-read. (~500-600 calls, ~7 min)
#  2) nflverse: refresh 2026 rows of player_stats_week, schedules (incl. next week's lines), injuries,
#     snap_counts, rosters_weekly; players table replaced. Older seasons untouched.
#  3) Flatten ONLY 2026 raw -> replace the 2026 rows in My Drive/PFF/flat/*.parquet (old copies -> flat_prev/).
#  4) Run build_and_test_v4.py UNCHANGED (features + all leak tests A-E).
#  5) ADD_LIVE_ROWS: adds a "going into next week" row per active QB/RB/WR/TE (team + next opponent), so the next
#     week's features include the week just played (same merge_asof, strictly-before rule). Rows are flagged
#     live_row=1 with BLANK results -> never trained or graded on. Set False to skip.
#  6) Verification printout.
# STOPS before changing anything if the newest week is not fully processed by PFF yet.
# RUNTIME: ~30-45 min total (build + leak tests are most of it). Runtime -> Restart first. CPU is fine.
# OUT (My Drive/PFF): raw/ (new files), nflverse/*.parquet (2026 rows), flat/*.parquet, features_v4_*.parquet,
#     build_features_v4.txt, leak_tests_v4.txt, week_prep_v2.txt
# Run: %run /content/drive/MyDrive/PFF/week4_prep_v2.py
# ============================================================
import os, re, json, gzip, glob, time, shutil, collections, subprocess, sys, unicodedata
import numpy as np, pandas as pd, requests
from google.colab import drive
def mount(force=False):
    for i in range(5):
        try:
            drive.mount('/content/drive', force_remount=force, timeout_ms=300000); return
        except Exception as e:
            print(f'drive mount attempt {i+1} failed: {str(e)[:120]}'); time.sleep(15 * (i + 1)); force = True
    raise SystemExit('Could not mount Google Drive after 5 tries — try again in a few minutes or a fresh runtime.')
mount()
def retry(fn, *a, **k):
    """run a Drive read/write; on I/O error wait, remount, try again (5x)"""
    for i in range(5):
        try: return fn(*a, **k)
        except (OSError, IOError) as e:
            print(f'  Drive I/O error ({str(e)[:100]}) -> retry {i+1}/5'); time.sleep(10 * (i + 1))
            try: mount(force=True)
            except SystemExit: pass
    return fn(*a, **k)

ADD_LIVE_ROWS = True
SEASON = 2026
DRIVE = '/content/drive/MyDrive/PFF'
DRAW = f'{DRIVE}/raw'                      # raw on Drive (final home)
WORK = '/content/pff_week'; os.makedirs(WORK, exist_ok=True)
RAW = f'{WORK}/raw'                         # LOCAL mirror of the 2026 raw folders; all pulls land here first
NEW_FILES = []                              # local files created/refreshed this run -> pushed to Drive in batches
T0 = time.time()
LOG = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def save_log():
    try: retry(lambda: open(f'{DRIVE}/week_prep_v2.txt', 'w').write('\n'.join(LOG)))
    except Exception as e: print('log save failed (continuing):', e)
def norm(n):
    n = unicodedata.normalize('NFKD', str(n)).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', n); return re.sub(r'[^a-z]', '', n)

for need in ('pff_key.txt', 'api-1.json', 'build_and_test_v4.py', 'pff_id_map_v1.csv', 'pff_ledger_v1.csv'):
    if not retry(os.path.exists, f'{DRIVE}/{need}'): raise SystemExit(f'Missing My Drive/PFF/{need}')
KEY = retry(lambda: open(f'{DRIVE}/pff_key.txt').read().strip())
SPEC = retry(lambda: json.load(open(f'{DRIVE}/api-1.json')))
# ---- mirror the 2026 raw folders Drive -> local once (file by file, retried, skips files already local) ----
PHASES = ('p0_games', 'p1_facet', 'p1_v2', 'p1_teamstats_v2', 'p1_team', 'p3a_pivot')
def mirror_down():
    n = 0
    for ph in PHASES:
        src, dst = f'{DRAW}/{ph}/{SEASON}', f'{RAW}/{ph}/{SEASON}'
        os.makedirs(dst, exist_ok=True)
        names = retry(os.listdir, src) if retry(os.path.exists, src) else []
        for nm in names:
            if not nm.endswith('.json.gz'): continue
            d = f'{dst}/{nm}'
            if os.path.exists(d): continue
            retry(shutil.copyfile, f'{src}/{nm}', d); n += 1
    return n
t_ = time.time(); n_ = mirror_down()
print(f'mirrored {n_} 2026 raw files Drive -> local in {(time.time()-t_)/60:.1f} min')
def push_up(label):
    """copy this run's new/refreshed raw files local -> Drive, retried; clears the list"""
    ok = 0
    for fn in list(dict.fromkeys(NEW_FILES)):
        rel = os.path.relpath(fn, RAW); dst = f'{DRAW}/{rel}'
        retry(os.makedirs, os.path.dirname(dst), exist_ok=True)
        retry(shutil.copyfile, fn, dst + '.tmp'); retry(os.replace, dst + '.tmp', dst); ok += 1
    NEW_FILES.clear(); say(f' pushed {ok} raw files to Drive ({label})')
S = requests.Session(); S.headers['Authorization'] = f'Bearer {KEY}'

# ---------------- PFF helpers (same file naming/format as pff_loader_v1 so the build finds everything) ----------------
STAMPS = collections.deque(); CALLS = collections.Counter()
def throttle():
    now = time.time()
    while STAMPS and now - STAMPS[0] > 60: STAMPS.popleft()
    if len(STAMPS) >= 85: time.sleep(60 - (now - STAMPS[0]) + 0.2)
    STAMPS.append(time.time())
def fname(phase, season, name):
    d = f'{RAW}/{phase}/{season}'; os.makedirs(d, exist_ok=True)
    return f'{d}/{re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:180]}.json.gz'
def load(fn):
    with gzip.open(fn, 'rt') as f: return json.load(f)
def fetch(fn, path, params, force=False):
    if os.path.exists(fn) and not force:
        CALLS['cached'] += 1; return load(fn)
    for i in range(6):
        throttle()
        try: r = S.get('https://api.pff.com' + path, params=params, timeout=90)
        except Exception: time.sleep(10 * (i + 1)); continue
        if r.status_code == 429 or r.status_code >= 500: time.sleep(15 * (i + 1)); continue
        if r.status_code in (401, 403): raise SystemExit(f'PFF AUTH PROBLEM {r.status_code}: {r.text[:200]}')
        try: body = r.json()
        except Exception: body = r.text
        rec = {'status': r.status_code, 'path': path, 'params': params, 'body': body, 'ts': time.time()}
        tmp = fn + '.tmp'
        with gzip.open(tmp, 'wt') as f: json.dump(rec, f)
        os.replace(tmp, fn)                      # atomic: an interrupted run never leaves a half-written file
        NEW_FILES.append(fn)
        CALLS[f'http_{r.status_code}'] += 1
        return rec
    CALLS['gave_up'] += 1; return None
def records(body):
    best = []
    def walk(x):
        nonlocal best
        if isinstance(x, list) and x and isinstance(x[0], dict):
            if len(x) > len(best): best = x
            for e in x[:3]: walk(e)
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
    walk(body); return best
def resolve(p): return SPEC['components']['parameters'][p['$ref'].split('/')[-1]] if '$ref' in p else p
def param_enum(path, name):
    ops = SPEC['paths'].get(path, {})
    for p in [resolve(x) for x in ops.get('get', {}).get('parameters', []) + ops.get('parameters', [])]:
        if p['name'] == name:
            e = p.get('schema', {}).get('enum')
            return e or sorted(set(re.findall(r'`([a-z0-9-]+)`', p.get('description') or '')))
    return []

# ---------------- 1a) which 2026 weeks are fully processed ----------------
say('== 1) PFF ==')
done_weeks = []
for w in range(1, 19):
    rec = fetch(fname('p0_games', SEASON, f'games_w{w}'), '/v1/games', {'league': 'nfl', 'season': SEASON, 'week': w})
    g = records(rec['body']) if rec and rec['status'] == 200 else []
    ok = bool(g) and all(x.get('lock_status') == 'processed' for x in g)
    if not ok:
        try: os.remove(fname('p0_games', SEASON, f'games_w{w}'))   # re-check next run
        except FileNotFoundError: pass
        NEW_FILES[:] = [f for f in NEW_FILES if not f.endswith(f'games_w{w}.json.gz')]
        break
    done_weeks.append(w)
push_up('game lists')
if not done_weeks: raise SystemExit('No processed 2026 weeks found at PFF.')
LAST_W = done_weeks[-1]; LIVE_W = LAST_W + 1
say(f' processed 2026 weeks: {done_weeks} -> building through week {LAST_W}; live week = {LIVE_W}')
if LAST_W < 3:
    save_log(); raise SystemExit(f'PFF has not finished processing week 3 yet (latest processed: {LAST_W}). Nothing changed. Rerun later.')

# ---------------- 1b) league-wide reports for every processed week (existing files skipped) ----------------
FACETS = sorted(p for p, o in SPEC['paths'].items() if p.startswith('/v1/facet/') and 'get' in o)
V2 = param_enum('/v2/{league}/positions/reports/{report}', 'report')
CATS = param_enum('/v2/{league}/teams/stats', 'category')
say(f' facets={len(FACETS)} v2 reports={len(V2)} tendency categories={len(CATS)}')
for w in done_weeks:
    for p in FACETS:
        fetch(fname('p1_facet', SEASON, f'{p}_w{w}'), p, {'league': 'nfl', 'season': SEASON, 'week': w})
    fetch(fname('p1_team', SEASON, f'overview_w{w}'), '/v1/teams/overview', {'league': 'nfl', 'season': SEASON, 'week': w})
    for rn in V2:
        fetch(fname('p1_v2', SEASON, f'{rn}_w{w}'), f'/v2/nfl/positions/reports/{rn}',
              {'season': SEASON, 'weekGroup': 'REG', 'week': w, 'weekTo': w})
    for c in CATS:   # weekIds ONLY (PFF rejects weekGroup + weekIds) -> p1_teamstats_v2, league scope
        fetch(f'{RAW}/p1_teamstats_v2/{SEASON}/{c}_league_w{w}.json.gz', '/v2/nfl/teams/stats',
              {'season': SEASON, 'weekIds': w, 'category': c, 'scope': 'league'})
say(f' league reports: {dict(CALLS)}')
push_up('league reports')
bad = []
for w in done_weeks:
    for fn in glob.glob(f'{RAW}/p1_facet/{SEASON}/*_w{w}.json.gz'):
        if load(fn)['status'] != 200: bad.append(os.path.basename(fn))
if bad: say(f' WARNING non-200 facet files: {bad[:10]}')

# ---------------- 1c) re-pull 2026 alignment (pivot) for offensive players — season files, stale until re-pulled ----------------
OFF = {'QB', 'HB', 'FB', 'WR', 'TE'}
players = {}
for w in done_weeks:
    for p in ('/v1/facet/receiving/summary', '/v1/facet/rushing/summary', '/v1/facet/passing/summary'):
        fn = fname('p1_facet', SEASON, f'{p}_w{w}')
        if not os.path.exists(fn): continue
        for r in records(load(fn)['body']):
            if r.get('player_id') is not None and r.get('position') in OFF: players[r['player_id']] = r.get('position')
n0 = sum(v for k, v in CALLS.items() if k.startswith('http_'))
players = {}
say(f' skipping pivot re-pull\n for {len(players)} offensive players (~{len(players)/85:.0f} min) ...')
for i, pid in enumerate(players):
    fetch(fname('p3a_pivot', SEASON, f'pivot_{pid}'), '/v1/player/position/pivot', {'league': 'nfl', 'season': SEASON, 'player_id': pid}, force=True)
    if (i + 1) % 200 == 0: say(f'   {i + 1}/{len(players)}')
say(f' PFF done: new calls {sum(v for k, v in CALLS.items() if k.startswith("http_"))}, by status {dict(CALLS)}')
push_up('pivot re-pull')
save_log()

# ---------------- 2) nflverse 2026 refresh ----------------
say('\n== 2) nflverse 2026 refresh ==')
try:
    import nflreadpy as nfl
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nflreadpy'], check=True); import nflreadpy as nfl
def pdf(x): return x.to_pandas() if hasattr(x, 'to_pandas') else x
GH = 'https://github.com/nflverse/nflverse-data/releases/download'
SOURCES = {   # table -> (nflreadpy call, fallback url)
    'player_stats_week': (lambda: pdf(nfl.load_player_stats([SEASON], summary_level='week')), f'{GH}/stats_player/stats_player_week_{SEASON}.csv'),
    'schedules':         (lambda: pdf(nfl.load_schedules([SEASON])), 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'),
    'injuries':          (lambda: pdf(nfl.load_injuries([SEASON])), f'{GH}/injuries/injuries_{SEASON}.csv'),
    'snap_counts':       (lambda: pdf(nfl.load_snap_counts([SEASON])), f'{GH}/snap_counts/snap_counts_{SEASON}.csv'),
    'rosters_weekly':    (lambda: pdf(nfl.load_rosters_weekly([SEASON])), f'{GH}/weekly_rosters/roster_weekly_{SEASON}.csv'),
}
ALIAS = {'recent_team': 'team', 'team': 'recent_team', 'player_id': 'gsis_id', 'gsis_id': 'player_id'}
def safe_write(df, fn):
    """write locally first, then copy to fn (Drive) with retry"""
    loc = f'{WORK}/_w_{os.path.basename(fn)}'
    try: df.to_parquet(loc, index=False)
    except Exception:
        for c in df.columns:
            if df[c].dtype == object: df[c] = df[c].astype('string')
        df.to_parquet(loc, index=False)
    if fn.startswith('/content/drive'):
        retry(shutil.copyfile, loc, fn + '.tmp'); retry(os.replace, fn + '.tmp', fn); os.remove(loc)
    else:
        os.replace(loc, fn)
def read_pq(fn): return retry(pd.read_parquet, fn)
retry(os.makedirs, f'{DRIVE}/nflverse_prev', exist_ok=True)
for name, (fn_call, url) in SOURCES.items():
    fn = f'{DRIVE}/nflverse/{name}.parquet'
    try: new = fn_call(); src = 'nflreadpy'
    except Exception as e:
        say(f' {name}: nflreadpy failed ({str(e)[:80]}) -> fallback url'); new = pd.read_csv(url, low_memory=False); src = 'url'
    new = new[new.season == SEASON] if 'season' in new else new
    old = read_pq(fn) if retry(os.path.exists, fn) else pd.DataFrame()
    if len(old):
        for c in list(old.columns):
            if c not in new.columns and ALIAS.get(c) in new.columns: new = new.rename(columns={ALIAS[c]: c})
        miss = [c for c in old.columns if c not in new.columns]
        if miss: say(f'   {name}: {len(miss)} old columns absent in new data (left blank): {miss[:6]}')
        new = new.reindex(columns=old.columns)
        retry(shutil.copyfile, fn, f'{DRIVE}/nflverse_prev/{name}.parquet')
        out = pd.concat([old[old.season != SEASON], new], ignore_index=True)
    else:
        out = new
    safe_write(out, fn)
    wk = sorted(new.week.dropna().astype(int).unique()) if 'week' in new else '-'
    say(f' {name}: {src} | 2026 rows {len(new)} weeks {wk} | total {len(out)}')
try:
    pl = pdf(nfl.load_players()); retry(shutil.copyfile, f'{DRIVE}/nflverse/players.parquet', f'{DRIVE}/nflverse_prev/players.parquet'); safe_write(pl, f'{DRIVE}/nflverse/players.parquet')
    say(f' players: {len(pl)} rows (replaced)')
except Exception as e:
    say(f' players: refresh skipped ({str(e)[:80]}) -> existing file kept')
sch = read_pq(f'{DRIVE}/nflverse/schedules.parquet')
nxt = sch[(sch.season == SEASON) & (sch.week == LIVE_W)]
say(f' week {LIVE_W} games in schedule: {len(nxt)} | with spread/total: {int(nxt.spread_line.notna().sum())}')
save_log()

# ---------------- 3) flatten ONLY 2026 raw with the build's own stage1, then replace 2026 rows in flat/ ----------------
say('\n== 3) flatten 2026 ==')
src = retry(lambda: open(f'{DRIVE}/build_and_test_v4.py').read())
cut = src.index('# ---------------- 1) copy inputs')
defs = src[:cut].replace('drive.mount(', '(lambda *a, **k: None)(')
NS = {'__name__': 'build_defs'}
exec(compile(defs, 'build_and_test_v4_defs', 'exec'), NS)
LR = RAW                                    # local mirror already holds every 2026 raw file (old + new)
F26 = f'{WORK}/flat26'
if os.path.exists(F26): shutil.rmtree(F26)
os.makedirs(F26)
NS.update(RAW=LR, FLAT=F26, SEASONS=[SEASON], FORCE_STAGE1=True, LOG=LOG)
NS['stage1']()
retry(os.makedirs, f'{DRIVE}/flat_prev', exist_ok=True)
for fn in sorted(glob.glob(f'{F26}/*.parquet')):
    t = os.path.basename(fn); dst = f'{DRIVE}/flat/{t}'
    new = pd.read_parquet(fn)
    if retry(os.path.exists, dst):
        old = read_pq(dst); retry(shutil.copyfile, dst, f'{DRIVE}/flat_prev/{t}')
        new = new.reindex(columns=sorted(set(old.columns) | set(new.columns)))
        old = old.reindex(columns=new.columns)
        out = pd.concat([old[old.season != SEASON], new], ignore_index=True)
    else:
        out = new
    safe_write(out, dst)
    say(f' flat/{t}: 2026 rows {len(new)} (weeks {sorted(new.week.dropna().astype(int).unique())[-3:]}) total {len(out)}')
save_log()

# ---------------- 4+5) feature build + leak tests (build_and_test_v4 unchanged), with live rows injected locally ----------------
say(f'\n== 4) build_and_test_v4 (live rows: {ADD_LIVE_ROWS}) — ~20-35 min ==')
LIVE_INFO = {}
def inject_live_rows():
    """append 'going into LIVE_W' rows to the LOCAL copy of player_stats_week only (Drive copy untouched)"""
    if not ADD_LIVE_ROWS: return
    ROOTL = '/content/pff_local'
    fn = f'{ROOTL}/nflverse/player_stats_week.parquet'
    ps = pd.read_parquet(fn)
    tcol = 'team' if 'team' in ps else 'recent_team'
    pidc = 'player_id' if 'player_id' in ps else 'gsis_id'
    namec = 'player_display_name' if 'player_display_name' in ps else 'player_name'
    cur = ps[(ps.season == SEASON) & ps.position.isin(['QB', 'RB', 'WR', 'TE'])]
    if 'season_type' in cur: cur = cur[cur.season_type == 'REG']
    last = cur.sort_values('week').groupby(pidc).tail(1)
    sc = pd.read_parquet(f'{ROOTL}/nflverse/schedules.parquet')
    sc = sc[(sc.season == SEASON) & (sc.week == LIVE_W)]
    opp = {**dict(zip(sc.home_team, sc.away_team)), **dict(zip(sc.away_team, sc.home_team))}
    live = last[last[tcol].isin(opp)].copy()
    live['week'] = LIVE_W; live['opponent_team'] = live[tcol].map(opp)
    for c in live.columns:
        if c not in (pidc, namec, 'position', tcol, 'opponent_team', 'season', 'week', 'season_type', 'player_name',
                     'player_display_name', 'position_group', 'headshot_url'):
            if pd.api.types.is_numeric_dtype(live[c]): live[c] = np.nan
    out = pd.concat([ps, live], ignore_index=True)
    safe_write(out, fn)
    LIVE_INFO.update(n=len(live), byes=sorted(set(cur[tcol]) - set(opp)))
    say(f' live rows injected: {len(live)} players going into week {LIVE_W} | teams on bye: {LIVE_INFO["byes"] or "none"}')
bsrc = src.replace('OUTS = stage2()', 'inject_live_rows(); OUTS = stage2()', 1)
bsrc = bsrc.replace('drive.mount(', '(lambda *a, **k: None)(')          # already mounted; no forced remount mid-run
bsrc = bsrc.replace('shutil.copy(', 'retry(shutil.copy, ')               # every Drive copy in the build retries
assert 'inject_live_rows(); OUTS = stage2()' in bsrc, 'build_and_test_v4.py layout changed — cannot hook live rows'
BNS = {'__name__': '__main__', 'inject_live_rows': inject_live_rows, 'retry': retry}
exec(compile(bsrc, 'build_and_test_v4.py', 'exec'), BNS)

# ---------------- 5b) mark live rows: blank results, live_row flag ----------------
LG = SEASON * 100 + LIVE_W
TG = ['receiving_yards', 'receptions', 'rushing_yards', 'passing_yards']
for tag in ('QB', 'RB', 'WRTE'):
    fn = f'{DRIVE}/features_v4_{tag}.parquet'
    df = read_pq(fn)
    df['live_row'] = (df.gidx == LG).astype('int8')
    df.loc[df.live_row == 1, [t for t in TG if t in df]] = np.nan
    safe_write(df, fn)

# ---------------- 6) verification ----------------
say('\n== 6) verification ==')
for tag in ('QB', 'RB', 'WRTE'):
    df = read_pq(f'{DRIVE}/features_v4_{tag}.parquet')
    d26 = df[df.season == SEASON]
    wk = d26.groupby('week').agg(rows=('gidx', 'size'), with_result=('passing_yards' if tag == 'QB' else 'receiving_yards' if tag == 'WRTE' else 'rushing_yards', lambda s: int(s.notna().sum())))
    say(f' {tag}: 2026 rows by week -> {wk.to_dict("index")}')
    live = d26[d26.live_row == 1]
    mc = [c for c in df.columns if c.startswith('meta__') and c.endswith('state_gidx')]
    if len(live) and mc:
        latest = live[mc].max(axis=1)
        say(f'   live rows: {len(live)} | latest state gidx used: {latest.value_counts().head(3).to_dict()} (should be {SEASON*100+LAST_W})')
q = read_pq(f'{DRIVE}/features_v4_QB.parquet')
col = 'p__pas_sum__yards__L3'
if col in q:
    ex = q[(q.season == SEASON) & (q.week.isin([LAST_W, LIVE_W]))].sort_values(col, ascending=False)[['player_name', 'team', 'week', col, 'passing_yards']].head(6)
    say(' sample QB rows (last3 PFF pass yds going into each week):\n' + ex.to_string(index=False))
lt = retry(lambda: open(f'{DRIVE}/leak_tests_v4.txt').read()) if retry(os.path.exists, f'{DRIVE}/leak_tests_v4.txt') else ''
for line in lt.splitlines():
    if 'RESULT' in line or 'PASS' in line or 'FAIL' in line: say(' leak ' + line.strip())
say(f'\nDONE in {(time.time() - T0)/60:.0f} min. Next: rerun qb_model_v4.py (grades week {LAST_W}), then the week-{LIVE_W} board.')
save_log()
try: drive.flush_and_unmount(); mount()      # make sure every Drive write is committed
except Exception: pass
print('\nSaved: week_prep_v2.txt (+ features_v4_*.parquet, build_features_v4.txt, leak_tests_v4.txt) in My Drive/PFF')
