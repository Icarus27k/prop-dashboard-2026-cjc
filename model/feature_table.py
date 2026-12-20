# ============================================================
# BUILD + LEAK TESTS v4  (plan step 5) — ONE CELL, runs entirely on Colab local disk
#   Drive is read once (copy inputs to /content/pff_local) and written once (copy outputs back).
#   v4 = build v3 logic + leak tests v4, unchanged.
#   v3 vs v2: ledger fallback only when ZERO columns match (v2 kept ~4,600 duplicate columns by mistake)
#   v2 vs v1: base rows now include players who PLAYED (snap_counts offense_snaps>0) but recorded no stat (targets=0),
#             temp/wind dropped (nflverse stores post-game actuals), lines flagged as closing lines in the ledger.
#   Stage 1  flatten every raw PFF file that feeds the model -> My Drive/PFF/flat/<table>.parquet  (cached, per table)
#   Stage 2  feature table, one row per player-game, QB/RB/WR/TE, 2021-2026 REG season
#            every feature = state of the world BEFORE the game (merge_asof on gidx, no exact match)
#   Output   features_v1_QB.parquet / features_v1_RB.parquet / features_v1_WRTE.parquet
#            features_ledger_v4.csv       one row per feature column (source, stat, window, how built)
#            pff_ledger_v4_accounted.csv  the 7,717-column PFF ledger + how each column was used
#            build_features_v4.txt        run log + row counts
#   Run:  %run /content/drive/MyDrive/PFF/build_and_test_v4.py        (~15-30 min first run, stage 1 cached after)
# ============================================================
import os, re, json, gzip, glob, time, collections
import numpy as np, pandas as pd
import shutil, gc
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
DRIVE = '/content/drive/MyDrive/PFF'
ROOT = '/content/pff_local'


ROOT = globals().get('ROOT', '/content/pff_local'); RAW = f'{ROOT}/raw'; FLAT = f'{ROOT}/flat'; NV = f'{ROOT}/nflverse'
FORCE_STAGE1 = globals().get('FORCE_STAGE1', False)   # True = re-flatten everything
os.makedirs(FLAT, exist_ok=True)
SEASONS   = list(range(2021, 2027))
POS_KEEP  = ['QB', 'RB', 'WR', 'TE']
TARGETS   = ['receiving_yards', 'receptions', 'rushing_yards', 'passing_yards']
WINDOWS   = {'L3': 3, 'L6': 6}          # + 'S' = season-to-date
ID_COLS   = {'draft_season', 'eligible_season', 'franchise_id', 'jersey_number', 'player', 'player_game_count',
             'player_id', 'position', 'team', 'team_name', 'coverage_player_id', 'season', 'week', 'gidx',
             'team_id', 'abbreviation', 'name', 'game_id', 'opponent', 'home', 'away'}
# canonical copies only (handoff "Decisions made"); everything else in raw stays on Drive untouched
SKIP_REPORTS = {'defense/coverage_matchup',                       # == receiving/coverage byte-for-byte
                'passing/depth', 'passing/pressure', 'passing/concept',   # ⊆ passing/detail
                'field_goal/summary', 'punting/summary', 'kickoff/summary', 'return/summary', 'special/summary'}
PFF2NV = {'ARZ': 'ARI', 'BLT': 'BAL', 'CLV': 'CLE', 'HST': 'HOU', 'LAR': 'LA', 'SL': 'LA', 'SD': 'LAC', 'OAK': 'LV', 'JAC': 'JAX'}
def nv_team(t): return PFF2NV.get(str(t), str(t))

LOG = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
def load(fn):
    with gzip.open(fn, 'rt') as f: return json.load(f)
def records(body):
    """largest list of dicts anywhere in the body"""
    best = []
    def walk(x):
        nonlocal best
        if isinstance(x, list) and x and isinstance(x[0], dict):
            if len(x) > len(best): best = x
            for e in x[:3]: walk(e)
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
    walk(body); return best
def v2_rows(body):
    if isinstance(body, dict) and 'rows' in body:
        rows = body['rows']
        if rows and isinstance(rows[0], list):
            keys = [c.get('key') if isinstance(c, dict) else c for c in body.get('columns', [])]
            rows = [dict(zip(keys, r)) for r in rows]
        return rows
    return []
def flat(rows):
    df = pd.json_normalize(rows, sep='_') if rows else pd.DataFrame()
    df.columns = [re.sub(r'[^0-9a-zA-Z_]+', '_', c) for c in df.columns]
    return df
def numcols(df, drop=ID_COLS):
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
def gidx_of(season, week): return season * 100 + week
import unicodedata
def norm_name(n):
    n = unicodedata.normalize('NFKD', str(n)).encode('ascii', 'ignore').decode().lower()
    n = re.sub(r'\b(jr|sr|ii|iii|iv|v)\b', '', n); return re.sub(r'[^a-z]', '', n)
def slug(report): return re.sub(r'[^a-z0-9]+', '_', report.lower()).strip('_')

# ============================================================ STAGE 1: flatten
def stage1():
    say('== STAGE 1: flatten raw -> flat/*.parquet ==')
    # ---- p1_facet (v1 league-wide): one parquet per report (coverage -> 3 tables, direction -> nested) ----
    buckets = collections.defaultdict(list); n_files = 0
    have_facet = bool(glob.glob(f'{FLAT}/facet_*.parquet')) and not FORCE_STAGE1
    if have_facet: say('   facet parquets already in flat/ -> skipped (set FORCE_STAGE1=True to redo)')
    for s in ([] if have_facet else SEASONS):
        for fn in sorted(glob.glob(f'{RAW}/p1_facet/{s}/_v1_facet_*_w*.json.gz')):
            m = re.search(r'_w(\d+)\.json\.gz$', fn); w = int(m.group(1))
            if w > 18: continue                                   # REG season only in v1 (postseason stays on Drive)
            rec = load(fn)
            if rec['status'] != 200: continue
            report = rec['path'].replace('/v1/facet/', '')
            if report in SKIP_REPORTS: continue
            n_files += 1
            body = rec['body']
            if report == 'receiving/coverage':
                cov = body.get('receiving_coverage_stats', body)
                if isinstance(cov, dict):
                    for k, v in cov.items():
                        if isinstance(v, list) and v and isinstance(v[0], dict):
                            df = flat(v); df['season'] = s; df['week'] = w
                            buckets[f'facet_receiving_coverage_{slug(k)}'].append(df)
                continue
            if report == 'rushing/direction':
                rows = []
                for r in body.get('rushing_direction_stats', records(body)):
                    base = {k: v for k, v in r.items() if k != 'directions'}
                    for dd in r.get('directions', []) or []: rows.append({**base, **dd})
                df = flat(rows)
                if len(df) and 'direction' in df:      # pivot directions wide: one row per player-game
                    keep = [c for c in df.columns if c not in ('direction',)]
                    idc = [c for c in keep if c in ID_COLS]
                    vals = [c for c in keep if c not in ID_COLS]
                    df = df.pivot_table(index=idc, columns='direction', values=vals, aggfunc='first')
                    df.columns = [f'{a}_{slug(b)}' for a, b in df.columns]; df = df.reset_index()
                df['season'] = s; df['week'] = w
                buckets[f'facet_{slug(report)}'].append(df); continue
            df = flat(records(body)); df['season'] = s; df['week'] = w
            buckets[f'facet_{slug(report)}'].append(df)
        say(f'   facet {s}: files read so far {n_files}')
    for k, parts in buckets.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(f'{FLAT}/{k}.parquet', index=False)
        say(f'   wrote {k}: rows={len(df)} cols={df.shape[1]}')
    # ---- p1_v2 (19 league-wide v2 reports) ----
    buckets = collections.defaultdict(list)
    have_v2 = bool(glob.glob(f'{FLAT}/v2_*.parquet')) and not FORCE_STAGE1
    for s in ([] if have_v2 else SEASONS):
        for fn in sorted(glob.glob(f'{RAW}/p1_v2/{s}/*_w*.json.gz')):
            m = re.match(r'(.*)_w(\d+)\.json\.gz$', os.path.basename(fn)); rep, w = m.group(1), int(m.group(2))
            if w > 18: continue
            rec = load(fn)
            if rec['status'] != 200: continue
            df = flat(v2_rows(rec['body']))
            if not len(df): continue
            pid = next((c for c in df.columns if re.fullmatch(r'player_?id', c, re.I)), None)
            if pid is None: say(f'   v2 {rep}: no player id column -> skipped'); continue
            df = df.rename(columns={pid: 'player_id'}); df['season'] = s; df['week'] = w
            buckets[f'v2_{slug(rep)}'].append(df)
    for k, parts in buckets.items():
        df = pd.concat(parts, ignore_index=True); df.to_parquet(f'{FLAT}/{k}.parquet', index=False)
        say(f'   wrote {k}: rows={len(df)} cols={df.shape[1]}')
    # ---- team tendencies (v2 teams/stats, weekIds=W, league scope) ----
    if FORCE_STAGE1 or not os.path.exists(f'{FLAT}/team_tendencies.parquet'):
        parts = []
        for s in SEASONS:
            for fn in sorted(glob.glob(f'{RAW}/p1_teamstats_v2/{s}/*_league_w*.json.gz')):
                m = re.match(r'(.*)_league_w(\d+)\.json\.gz$', os.path.basename(fn)); cat, w = m.group(1), int(m.group(2))
                rec = load(fn)
                if rec['status'] != 200: continue
                df = flat(v2_rows(rec['body']))
                if not len(df): continue
                tcol = 'abbreviation' if 'abbreviation' in df else next((c for c in df.columns if 'abbrev' in c), None)
                if tcol is None: continue
                df = df.rename(columns={tcol: 'abbreviation'})
                df = df[['abbreviation'] + [c for c in numcols(df) if not re.search(r'rank|percentile', c, re.I)]]
                df.columns = ['abbreviation'] + [f'{slug(cat)}__{c}' for c in df.columns[1:]]
                df['season'] = s; df['week'] = w; parts.append(df)
        if parts:
            tt = pd.concat(parts, ignore_index=True)
            tt = tt.groupby(['abbreviation', 'season', 'week'], as_index=False).first()
            tt.to_parquet(f'{FLAT}/team_tendencies.parquet', index=False)
            say(f'   wrote team_tendencies: rows={len(tt)} cols={tt.shape[1]}')
    # ---- team overview (weekly team grades) ----
    if FORCE_STAGE1 or not os.path.exists(f'{FLAT}/team_overview.parquet'):
        parts = []
        for s in SEASONS:
            for fn in sorted(glob.glob(f'{RAW}/p1_team/{s}/overview_w*.json.gz')):
                w = int(re.search(r'_w(\d+)\.', fn).group(1))
                if w > 18: continue
                rec = load(fn)
                if rec['status'] != 200: continue
                df = flat(records(rec['body']))
                if 'abbreviation' not in df: continue
                df['season'] = s; df['week'] = w; parts.append(df)
        if parts:
            to = pd.concat(parts, ignore_index=True); to.to_parquet(f'{FLAT}/team_overview.parquet', index=False)
            say(f'   wrote team_overview: rows={len(to)} cols={to.shape[1]}')
    # ---- p3a pivot: per-player weekly alignment (position groups: Slot / Wide / Inline / Backfield ...) ----
    if FORCE_STAGE1 or not os.path.exists(f'{FLAT}/pivot_alignment.parquet'):
        rows = []
        for s in SEASONS:
            for fn in glob.glob(f'{RAW}/p3a_pivot/{s}/pivot_*.json.gz'):
                pid = int(re.search(r'pivot_(\d+)\.', fn).group(1))
                rec = load(fn)
                if rec['status'] != 200: continue
                def walk(x, grp=None, pos=None):
                    if isinstance(x, dict):
                        g = x.get('group', grp); p = x.get('position', pos)
                        wk = x.get('weeks')
                        if isinstance(wk, list):
                            for e in wk:
                                if isinstance(e, dict):
                                    wid = e.get('week_id', e.get('week'))
                                    if wid is None: continue
                                    snaps = {k: v for k, v in e.items() if isinstance(v, (int, float)) and k not in ('week_id', 'week', 'season')}
                                    rows.append({'player_id': pid, 'season': e.get('season', s), 'week': wid, 'group': g, 'pos': p, **snaps})
                        for v in x.values(): walk(v, g, p)
                    elif isinstance(x, list):
                        for e in x: walk(e, grp, pos)
                walk(rec['body'])
        if rows:
            pv = pd.DataFrame(rows); pv = pv[(pv.week >= 1) & (pv.week <= 18)]
            pv.to_parquet(f'{FLAT}/pivot_alignment.parquet', index=False)
            say(f'   wrote pivot_alignment: rows={len(pv)} groups={sorted(pv.group.dropna().unique())[:12]}')
    say('   stage 1 done')

# ============================================================ helpers for stage 2
def add_gidx(df):
    df = df.copy(); df['gidx'] = gidx_of(df['season'].astype(int), df['week'].astype(int)); return df

def rolling_state(df, key, cols, prefix):
    """Per key: state AFTER each row (inclusive rolling). Applied later with merge_asof(allow_exact_matches=False),
       so the target game only ever sees rows with gidx < its own. Returns key, gidx, season, gp + feature cols."""
    df = df.sort_values([key, 'gidx']).reset_index(drop=True)
    g = df.groupby(key, sort=False)
    out = df[[key, 'gidx', 'season']].copy()
    out[f'{prefix}gp_prior'] = g.cumcount() + 1
    out[f'{prefix}gp_season'] = df.groupby([key, 'season'], sort=False).cumcount() + 1
    X = df[cols].astype('float32')
    blocks = [out]
    for wname, n in WINDOWS.items():
        r = X.groupby(df[key], sort=False).rolling(n, min_periods=1).mean().reset_index(level=0, drop=True).sort_index()
        r.columns = [f'{prefix}{c}__{wname}' for c in cols]; blocks.append(r.astype('float32'))
    r = X.groupby([df[key], df['season']], sort=False).expanding(min_periods=1).mean().reset_index(level=[0, 1], drop=True).sort_index()
    r.columns = [f'{prefix}{c}__S' for c in cols]; blocks.append(r.astype('float32'))
    st = pd.concat(blocks, axis=1)
    return st.groupby([key, 'gidx'], as_index=False).last()      # one state per key-game

def apply_state(base, state, left_key, right_key, prefix):
    """merge_asof: latest state with gidx STRICTLY BEFORE the target gidx. Season-to-date cols blanked if the
       latest state is from an earlier season."""
    b = base[[left_key, 'gidx', 'season']].copy(); b['_row'] = np.arange(len(b))
    b = b.dropna(subset=[left_key]).sort_values('gidx')
    st = state.rename(columns={right_key: left_key, 'gidx': 'gidx_state', 'season': 'season_state'}).sort_values('gidx_state')
    b[left_key] = b[left_key].astype(st[left_key].dtype)
    m = pd.merge_asof(b, st, left_on='gidx', right_on='gidx_state', by=left_key, allow_exact_matches=False, direction='backward')
    assert (m['gidx_state'].isna() | (m['gidx_state'] < m['gidx'])).all(), 'asof leak'
    scols = [c for c in m.columns if c.endswith('__S') or c.endswith('gp_season')]
    m.loc[m['season_state'] != m['season'], scols] = np.nan
    m = m.set_index('_row').reindex(range(len(base)))
    feats = [c for c in st.columns if c not in (left_key, 'gidx_state', 'season_state')]
    res = m[feats].copy()
    res[f'meta__{prefix}state_gidx'] = m['gidx_state'].values
    return res.reset_index(drop=True)

def team_aggregate(df, weight_col):
    """defender rows -> one row per (team, season, week): count stats summed, rate/grade stats snap-weighted."""
    cols = numcols(df)
    rate = [c for c in cols if re.search(r'grade|rate|percent|_per_|avg|ypa|yprr|rating|adot|prp|snaps_per', c)]
    cnt  = [c for c in cols if c not in rate]
    w = df[weight_col].fillna(0).clip(lower=0) if weight_col in df else pd.Series(1.0, index=df.index)
    keys = ['team_nv', 'season', 'week']
    sums = df.groupby(keys)[cnt].sum(min_count=1)
    num = df[rate].mul(w, axis=0).groupby([df[k] for k in keys]).sum(min_count=1)
    den = df[rate].notna().mul(w, axis=0).groupby([df[k] for k in keys]).sum()
    wm = num / den.replace(0, np.nan)
    out = pd.concat([sums, wm], axis=1).reset_index()
    return out, cnt, rate

# ============================================================ STAGE 2
def stage2(flat_override=None, out_tag='v4', write_ledgers=True, only=None):
    say('\n== STAGE 2: feature table ==')
    LEDGER = []          # feature ledger rows
    USE = {}             # flat table -> {col: how used}
    def F(table):
        if flat_override and table in flat_override: return flat_override[table].copy()
        fn = f'{FLAT}/{table}.parquet'
        return pd.read_parquet(fn) if os.path.exists(fn) else pd.DataFrame()

    # ---------- PFF ledger (pff_ledger_v1.csv: report,column,in_2025,in_2021,status) ----------
    led = pd.read_csv(f'{ROOT}/pff_ledger_v1.csv')
    assert {'report', 'column', 'status'} <= set(led.columns), f'unexpected ledger columns: {list(led.columns)}'
    scol = 'status'
    say(f'   ledger: {len(led)} rows; statuses: {led.status.value_counts().to_dict()}')
    def ledger_key(report):
        """'p1_facet:_v1_facet_receiving_coveragebody.receiving_coverage_stats.receivers' -> 'receiving_coverage_receivers'
           'p1_v2:passing-depth' -> 'passing_depth'; 'p1_teamstats_v2:defense-passing_league' -> 'teamstats_defense_passing'
           'p1_team:overview' -> 'overview'; 'p3a_pivot:pivotbody.snaps[].positions[].weeks' -> 'pivot_snaps_positions_weeks'"""
        r = str(report); phase, _, rest = r.partition(':')
        rep, _, tbl = rest.partition('body.')
        rep = re.sub(r'^_v1_facet_', '', rep)
        if phase == 'p1_teamstats_v2': rep = 'teamstats_' + re.sub(r'_league$', '', rep)
        tbl = tbl.replace('receiving_coverage_stats.', '')
        k = slug(rep) + (('_' + slug(tbl)) if tbl else '')
        return k
    led['_key'] = led.report.map(ledger_key)
    led['_col'] = led.column.astype(str).str.replace(r'[^0-9a-zA-Z_]+', '_', regex=True)
    screen = led[led.status.astype(str).str.match(r'^to screen')]        # 'to screen' + 'to screen (schema differs…)'; NOT 'rank … screen with care'
    SCREEN = collections.defaultdict(set)
    for k, c in zip(screen['_key'], screen['_col']): SCREEN[k].add(c)
    say(f'   "to screen" columns: {len(screen)} across {len(SCREEN)} ledger keys')
    TABLE2KEY = {'team_tendencies': 'teamstats', 'team_overview': 'overview',
                 'facet_rushing_direction': 'rushing_direction_rushing_direction_stats_directions'}
    def table_key(table):
        if table in TABLE2KEY: return TABLE2KEY[table]
        return re.sub(r'^facet_|^v2_', '', table)

    def screen_cols(table, df):
        """numeric columns of a flat table that the ledger marks 'to screen' (fallback: all numeric non-ID)"""
        nc = numcols(df); key = table_key(table)
        def kc(c):   # (ledger key, ledger column) for a flat column
            if table == 'team_tendencies':
                cat, _, col = c.partition('__'); return f'teamstats_{cat}', col
            return key, c
        cand = set().union(*[SCREEN[k] for k in SCREEN if k == key or (table == 'team_tendencies' and k.startswith('teamstats_'))]) if SCREEN else set()
        def matched(c):
            k, col = kc(c)
            if col in SCREEN.get(k, ()): return True
            if table == 'facet_rushing_direction': return any(col.startswith(x + '_') for x in SCREEN.get(k, ()))
            return False
        keep = [c for c in nc if matched(c)]
        if cand and not keep:
            say(f'   NOTE {table}: ledger key {key} matched 0/{len(nc)} numeric cols -> using all numeric non-ID cols (check ledger names)')
            keep = nc
        elif cand:
            say(f'   {table}: ledger keeps {len(keep)}/{len(nc)} numeric cols (rest are duplicates / ids / excluded)')
        elif not cand:
            say(f'   NOTE {table}: no ledger key matches {key} -> using all {len(nc)} numeric non-ID cols')
            keep = nc
        for c in nc: USE[kc(c)] = 'feature' if c in keep else 'not_screen'
        return keep

    # ---------- nflverse base rows + targets ----------
    ps = pd.read_parquet(f'{NV}/player_stats_week.parquet')
    if 'season_type' in ps: ps = ps[ps.season_type == 'REG']
    tcol = 'team' if 'team' in ps else 'recent_team'
    ps = ps.rename(columns={tcol: 'team'})
    pidc = 'player_id' if 'player_id' in ps else 'gsis_id'
    ps = ps.rename(columns={pidc: 'gsis_id'})
    ps = ps[ps.position.isin(POS_KEEP) & ps.season.isin(SEASONS)]
    base = ps[['gsis_id', 'player_display_name' if 'player_display_name' in ps else 'player_name', 'position', 'team',
               'opponent_team', 'season', 'week'] + [t for t in TARGETS if t in ps]].copy()
    base.columns = ['gsis_id', 'player_name', 'position', 'team', 'opponent', 'season', 'week'] + [t for t in TARGETS if t in ps]
    for t in TARGETS: base[t] = base[t].fillna(0).astype('float32')
    base = base.drop_duplicates(['gsis_id', 'season', 'week']).reset_index(drop=True)
    n_stat = len(base)
    # players who played (offense snaps > 0) but have no stat row -> add with targets = 0 (otherwise their unders never grade)
    sc = pd.read_parquet(f'{NV}/snap_counts.parquet')
    if 'game_type' in sc: sc = sc[sc.game_type == 'REG']
    sc = sc[sc.position.isin(POS_KEEP) & (sc.offense_snaps > 0) & sc.season.isin(SEASONS)].copy()
    pl = pd.read_parquet(f'{NV}/players.parquet')
    pfr_c = next((c for c in pl.columns if re.fullmatch(r'pfr_?(player_)?id', c)), None); gs_c = 'gsis_id' if 'gsis_id' in pl else next(c for c in pl.columns if 'gsis' in c)
    pm = pl[[pfr_c, gs_c]].dropna().drop_duplicates(pfr_c).rename(columns={pfr_c: 'pfr_player_id', gs_c: 'gsis_id'}) if pfr_c else pd.DataFrame(columns=['pfr_player_id', 'gsis_id'])
    sc = sc.merge(pm, on='pfr_player_id', how='left')
    # fallback by name+team+season+week via rosters_weekly
    if sc.gsis_id.isna().any() and os.path.exists(f'{NV}/rosters_weekly.parquet'):
        ro = pd.read_parquet(f'{NV}/rosters_weekly.parquet')
        nm = 'full_name' if 'full_name' in ro else 'player_name'
        ro = ro[['season', 'week', 'team', nm, 'gsis_id']].dropna().rename(columns={nm: 'player', 'gsis_id': 'gsis_ro'})
        ro['nk'] = ro.player.map(norm_name); sc['nk'] = sc.player.map(norm_name)
        sc = sc.merge(ro[['season', 'week', 'team', 'nk', 'gsis_ro']].drop_duplicates(['season', 'week', 'team', 'nk']), on=['season', 'week', 'team', 'nk'], how='left')
        sc['gsis_id'] = sc.gsis_id.fillna(sc.gsis_ro); sc = sc.drop(columns=['nk', 'gsis_ro'])
    say(f'   snap_counts player-games (offense snaps>0): {len(sc)}  gsis mapped: {sc.gsis_id.notna().mean():.1%}')
    sc = sc.dropna(subset=['gsis_id'])
    sc = sc[~(sc.gsis_id + '|' + sc.season.astype(str) + '|' + sc.week.astype(str)).isin(set(base.gsis_id + '|' + base.season.astype(str) + '|' + base.week.astype(str)))]
    zero = pd.DataFrame({'gsis_id': sc.gsis_id, 'player_name': sc.player, 'position': sc.position, 'team': sc.team, 'opponent': sc.opponent,
                         'season': sc.season, 'week': sc.week})
    for t in TARGETS: zero[t] = 0.0
    base = pd.concat([base, zero], ignore_index=True).drop_duplicates(['gsis_id', 'season', 'week'])
    base['zero_stat_row'] = (np.arange(len(base)) >= n_stat).astype(int)
    base = add_gidx(base).reset_index(drop=True)
    say(f'   base rows: {len(base)} = {n_stat} with stats + {len(base) - n_stat} played-but-no-stat (targets=0); seasons={sorted(base.season.unique())}')

    # PFF id map
    idm = pd.read_csv(f'{ROOT}/pff_id_map_v1.csv')
    pc = 'pff_id' if 'pff_id' in idm else next(c for c in idm.columns if re.search(r'pff_?id|player_id', c, re.I)); gc = 'gsis_id'
    idm = idm[[pc, gc]].dropna().rename(columns={pc: 'player_id', gc: 'gsis_id'})
    idm['player_id'] = idm['player_id'].astype(int)
    base = base.merge(idm.drop_duplicates('gsis_id'), on='gsis_id', how='left')
    say(f'   base rows with PFF id: {base.player_id.notna().sum()}/{len(base)}')

    # ---------- injuries: remove Out/Doubtful, count teammate absences ----------
    inj = pd.read_parquet(f'{NV}/injuries.parquet')
    if 'game_type' in inj: inj = inj[inj.game_type == 'REG']
    inj = inj[inj.report_status.isin(['Out', 'Doubtful'])].copy()
    inj['pg'] = inj.position.map(lambda p: 'OL' if p in ('T', 'G', 'C', 'OL', 'OT', 'OG') else p)
    ta = inj[inj.pg.isin(['QB', 'RB', 'WR', 'TE', 'OL'])].groupby(['season', 'week', 'team', 'pg']).size().unstack(fill_value=0)
    ta.columns = [f'ctx__teammates_out_{c}' for c in ta.columns]; ta = ta.reset_index()
    n0 = len(base)
    base = base.merge(inj[['season', 'week', 'gsis_id']].assign(_out=1).drop_duplicates(), on=['season', 'week', 'gsis_id'], how='left')
    base = base[base._out.isna()].drop(columns='_out').reset_index(drop=True)
    say(f'   removed Out/Doubtful rows: {n0 - len(base)}')
    base = base.merge(ta, on=['season', 'week', 'team'], how='left')
    for c in [c for c in base.columns if c.startswith('ctx__teammates_out_')]:
        base[c] = base[c].fillna(0).astype('float32'); LEDGER.append(dict(feature=c, source='nflverse injuries', stat='count Out/Doubtful teammates', window='target week', note='final report before game'))

    # ---------- game context from schedules ----------
    sch = pd.read_parquet(f'{NV}/schedules.parquet')
    if 'game_type' in sch: sch = sch[sch.game_type == 'REG']
    sch['gameday'] = pd.to_datetime(sch.gameday)
    h = sch[['season', 'week', 'home_team', 'away_team', 'spread_line', 'total_line', 'roof', 'surface', 'temp', 'wind', 'home_rest', 'away_rest', 'div_game', 'gameday']].copy()
    home = h.rename(columns={'home_team': 'team', 'away_team': 'opp_sched', 'home_rest': 'rest', 'away_rest': 'opp_rest'}); home['is_home'] = 1; home['team_spread'] = -home.spread_line
    away = h.rename(columns={'away_team': 'team', 'home_team': 'opp_sched', 'away_rest': 'rest', 'home_rest': 'opp_rest'}); away['is_home'] = 0; away['team_spread'] = away.spread_line
    ctx = pd.concat([home, away], ignore_index=True)
    ctx['implied_pts'] = ctx.total_line / 2 - ctx.team_spread / 2
    ctx['dome'] = ctx.roof.isin(['dome', 'closed']).astype(int)
    ctx['grass'] = ctx.surface.fillna('').str.contains('grass').astype(int)
    ctx = ctx[['season', 'week', 'team', 'is_home', 'team_spread', 'total_line', 'implied_pts', 'dome', 'grass', 'rest', 'opp_rest', 'div_game']]
    ctx.columns = ['season', 'week', 'team'] + [f'ctx__{c}' for c in ctx.columns[3:]]
    base = base.merge(ctx, on=['season', 'week', 'team'], how='left')
    for c in ctx.columns[3:]: LEDGER.append(dict(feature=c, source='nflverse schedules', stat=c.replace('ctx__', ''), window='target game',
                                                 note='CLOSING line (nflverse), not Friday line -> slightly optimistic in backtest; live board uses current line' if 'spread' in c or 'total' in c or 'implied' in c else 'known pre-game (temp/wind dropped: nflverse stores post-game actuals)'))
    say(f'   context join: spread present {base.ctx__team_spread.notna().mean():.1%}')

    # ---------- player form: every player-level PFF report ----------
    PLAYER_TABLES = {   # table -> (positions it applies to, short prefix)
        'facet_receiving_summary': (['RB', 'WR', 'TE'], 'rcv_sum'),   'facet_receiving_depth':   (['RB', 'WR', 'TE'], 'rcv_dep'),
        'facet_receiving_scheme':  (['RB', 'WR', 'TE'], 'rcv_sch'),   'facet_receiving_concept': (['RB', 'WR', 'TE'], 'rcv_con'),
        'facet_receiving_coverage_receivers': (['RB', 'WR', 'TE'], 'rcv_cov'),
        'facet_rushing_summary':   (['QB', 'RB', 'WR', 'TE'], 'rsh_sum'), 'facet_rushing_direction': (['QB', 'RB', 'WR', 'TE'], 'rsh_dir'),
        'facet_passing_summary':   (['QB'], 'pas_sum'),               'facet_passing_detail':    (['QB'], 'pas_det'),
        'facet_passing_allowed_pressure': (['QB'], 'pas_prs'),        'facet_signature_passing_time_in_pocket': (['QB'], 'pas_tip'),
        'facet_offense_summary':   (['QB', 'RB', 'WR', 'TE'], 'off_sum'),
        'v2_receiving': (['RB', 'WR', 'TE'], 'v2_rcv'), 'v2_rushing': (['QB', 'RB', 'WR', 'TE'], 'v2_rsh'), 'v2_passing': (['QB'], 'v2_pas'),
        'v2_passing_depth': (['QB'], 'v2_pdep'), 'v2_passing_pressure': (['QB'], 'v2_pprs'),
    }
    for t in [os.path.basename(f)[:-8] for f in glob.glob(f'{FLAT}/v2_*.parquet')]:
        if t not in PLAYER_TABLES and re.search(r'receiv|rush|pass', t) and not re.search(r'block|rush-def|pass-rush|pass_rush', t):
            PLAYER_TABLES[t] = (['QB', 'RB', 'WR', 'TE'], t)
    PSTATES = {}
    for table, (poss, pre) in PLAYER_TABLES.items():
        df = F(table)
        if not len(df): say(f'   {table}: not found, skipped'); continue
        df = add_gidx(df); df['player_id'] = df['player_id'].astype(int)
        cols = screen_cols(table, df)
        st = rolling_state(df, 'player_id', cols, f'p__{pre}__')
        PSTATES[table] = (poss, st, f'p__{pre}__')
        for c in cols:
            for wn in list(WINDOWS) + ['S']:
                LEDGER.append(dict(feature=f'p__{pre}__{c}__{wn}', source=table, stat=c, window=wn, note=f'player mean over prior games, positions {poss}'))
        LEDGER += [dict(feature=f'p__{pre}__gp_prior', source=table, stat='row count', window='all prior', note='games with a row in this report before the target game'),
                   dict(feature=f'p__{pre}__gp_season', source=table, stat='row count', window='S', note='games this season before the target game'),
                   dict(feature=f'meta__p__{pre}__state_gidx', source=table, stat='gidx', window='-', note='BOOKKEEPING: gidx of the last game the state came from; never a model input')]
        say(f'   player state {table}: rows={len(df)} stats={len(cols)} -> {st.shape[1]-3} feature cols')

    # ---------- alignment (pivot): slot / wide / inline share, prior games ----------
    pv = F('pivot_alignment')
    if len(pv):
        pv = add_gidx(pv); snapc = [c for c in pv.columns if c in ('offense', 'pass_route', 'run_block', 'pass_block', 'total', 'snaps')]
        sc = 'offense' if 'offense' in pv else (snapc[0] if snapc else None)
        if sc:
            pv['grp'] = pv['group'].astype(str).str.lower().str.replace(r'[^a-z]', '', regex=True)
            wide = pv.pivot_table(index=['player_id', 'season', 'week', 'gidx'], columns='grp', values=sc, aggfunc='sum').fillna(0)
            tot = wide.sum(axis=1).replace(0, np.nan)
            al = (wide.div(tot, axis=0) * 100).reset_index(); al.columns = [c if c in ('player_id', 'season', 'week', 'gidx') else f'aln_{c}_pct' for c in al.columns]
            al['aln_snaps'] = tot.values
            cols = [c for c in al.columns if c.startswith('aln_')]
            st = rolling_state(al, 'player_id', cols, 'p__aln__')
            PSTATES['pivot_alignment'] = (['QB', 'RB', 'WR', 'TE'], st, 'p__aln__')
            for c in cols:
                for wn in list(WINDOWS) + ['S']: LEDGER.append(dict(feature=f'p__aln__{c}__{wn}', source='p3a pivot', stat=c, window=wn, note='share of offensive snaps by alignment group'))
            LEDGER += [dict(feature='p__aln__gp_prior', source='p3a pivot', stat='row count', window='all prior', note='games before target'),
                       dict(feature='p__aln__gp_season', source='p3a pivot', stat='row count', window='S', note='games this season before target'),
                       dict(feature='meta__p__aln__state_gidx', source='p3a pivot', stat='gidx', window='-', note='BOOKKEEPING, never a model input')]
            say(f'   alignment groups: {cols}')

    # ---------- opponent defense: team-week aggregates from defender rows ----------
    DEF_TABLES = {'facet_defense_summary': ('snap_counts_defense', 'def_sum'), 'facet_defense_coverage': ('snap_counts_coverage', 'def_cov'),
                  'facet_defense_coverage_scheme': ('base_snap_counts_coverage', 'def_cvs'), 'facet_defense_pass_rush': ('snap_counts_pass_rush', 'def_prs'),
                  'facet_defense_run': ('snap_counts_run', 'def_run'), 'facet_signature_defense_slot_coverage': ('coverage_snaps', 'def_slot'),
                  'facet_signature_defense_outside_pass_rush': ('pass_rush_snaps', 'def_oprs'), 'facet_receiving_coverage_defenders': ('targets', 'def_vs')}
    TSTATES = {}
    DEFROWS = {}
    for table, (wcol, pre) in DEF_TABLES.items():
        df = F(table)
        if not len(df): say(f'   {table}: not found, skipped'); continue
        df = add_gidx(df)
        if 'team' not in df:      # defenders table has no team -> take it from defense/summary by player-week
            ds = F('facet_defense_summary')[['player_id', 'season', 'week', 'team', 'position']]
            df = df.merge(ds, on=['player_id', 'season', 'week'], how='left')
        df['team_nv'] = df['team'].map(nv_team)
        DEFROWS[table] = df
        cols = screen_cols(table, df)
        agg, cnt, rate = team_aggregate(df[['team_nv', 'season', 'week', 'gidx'] + cols + ([wcol] if wcol in df and wcol not in cols else [])], wcol)
        agg = add_gidx(agg); fcols = [c for c in agg.columns if c not in ('team_nv', 'season', 'week', 'gidx')]
        st = rolling_state(agg, 'team_nv', fcols, f'opp__{pre}__')
        TSTATES[table] = (st, f'opp__{pre}__', 'opponent')
        for c in fcols:
            for wn in list(WINDOWS) + ['S']:
                LEDGER.append(dict(feature=f'opp__{pre}__{c}__{wn}', source=table, stat=c, window=wn, note=f'opponent team-game {"snap-weighted mean" if c in rate else "sum"} over prior games'))
        LEDGER += [dict(feature=f'opp__{pre}__gp_prior', source=table, stat='row count', window='all prior', note='opponent team-games before target'),
                   dict(feature=f'opp__{pre}__gp_season', source=table, stat='row count', window='S', note='opponent team-games this season before target'),
                   dict(feature=f'meta__opp__{pre}__state_gidx', source=table, stat='gidx', window='-', note='BOOKKEEPING, never a model input')]
        say(f'   opp state {table}: team-games={len(agg)} stats={len(fcols)}')
    # own team blocking (OL) aggregates
    for table, (wcol, pre) in {'facet_offense_pass_blocking': ('snap_counts_pass_block', 'own_pb'), 'facet_offense_run_blocking': ('snap_counts_run_block', 'own_rb'),
                                'facet_offense_blocking': ('snap_counts_block', 'own_blk')}.items():
        df = F(table)
        if not len(df): continue
        df = add_gidx(df); df['team_nv'] = df['team'].map(nv_team)
        cols = screen_cols(table, df)
        agg, cnt, rate = team_aggregate(df[['team_nv', 'season', 'week', 'gidx'] + cols + ([wcol] if wcol in df and wcol not in cols else [])], wcol)
        agg = add_gidx(agg); fcols = [c for c in agg.columns if c not in ('team_nv', 'season', 'week', 'gidx')]
        TSTATES[table] = (rolling_state(agg, 'team_nv', fcols, f'own__{pre}__'), f'own__{pre}__', 'team')
        for c in fcols:
            for wn in list(WINDOWS) + ['S']: LEDGER.append(dict(feature=f'own__{pre}__{c}__{wn}', source=table, stat=c, window=wn, note='own team blockers, prior games'))
        LEDGER += [dict(feature=f'own__{pre}__gp_prior', source=table, stat='row count', window='all prior', note='own team-games before target'),
                   dict(feature=f'own__{pre}__gp_season', source=table, stat='row count', window='S', note='own team-games this season before target'),
                   dict(feature=f'meta__own__{pre}__state_gidx', source=table, stat='gidx', window='-', note='BOOKKEEPING, never a model input')]
        say(f'   own state {table}: team-games={len(agg)} stats={len(fcols)}')
    # team tendencies + team overview (opponent)
    for table, pre in (('team_tendencies', 'tend'), ('team_overview', 'ovw')):
        df = F(table)
        if not len(df): continue
        df = add_gidx(df); df['team_nv'] = df['abbreviation'].map(nv_team)
        cols = screen_cols(table, df)
        TSTATES[table] = (rolling_state(df, 'team_nv', cols, f'opp__{pre}__'), f'opp__{pre}__', 'opponent')
        for c in cols:
            for wn in list(WINDOWS) + ['S']: LEDGER.append(dict(feature=f'opp__{pre}__{c}__{wn}', source=table, stat=c, window=wn, note='opponent team weekly value, prior weeks'))
        LEDGER += [dict(feature=f'opp__{pre}__gp_prior', source=table, stat='row count', window='all prior', note='opponent team-weeks before target'),
                   dict(feature=f'opp__{pre}__gp_season', source=table, stat='row count', window='S', note='opponent team-weeks this season before target'),
                   dict(feature=f'meta__opp__{pre}__state_gidx', source=table, stat='gidx', window='-', note='BOOKKEEPING, never a model input')]
        say(f'   opp state {table}: team-weeks={len(df)} stats={len(cols)}')

    # ---------- WR vs CB: projected covering CB + shadow + direct history ----------
    CB = None
    dc = DEFROWS.get('facet_defense_coverage'); sl = F('facet_signature_defense_slot_coverage')
    if dc is not None and len(dc):
        cb = dc[dc.position.isin(['CB'])][['player_id', 'team_nv', 'season', 'week', 'gidx', 'snap_counts_coverage', 'grades_coverage_defense',
                                           'yards_per_coverage_snap', 'qb_rating_against', 'coverage_snaps_per_target', 'targets', 'receptions', 'yards']].copy()
        if len(sl):
            sl2 = sl[['player_id', 'season', 'week', 'coverage_snaps']].rename(columns={'coverage_snaps': 'slot_snaps'})
            cb = cb.merge(sl2, on=['player_id', 'season', 'week'], how='left')
        else: cb['slot_snaps'] = np.nan
        cb['slot_snaps'] = cb.slot_snaps.fillna(0); cb['out_snaps'] = (cb.snap_counts_coverage - cb.slot_snaps).clip(lower=0)
        cbc = ['snap_counts_coverage', 'slot_snaps', 'out_snaps', 'grades_coverage_defense', 'yards_per_coverage_snap', 'qb_rating_against', 'coverage_snaps_per_target', 'targets', 'yards']
        cbst = rolling_state(cb, 'player_id', cbc, 'cb__')
        # team of the CB as of each state row
        cbst = cbst.merge(cb[['player_id', 'gidx', 'team_nv']], on=['player_id', 'gidx'], how='left')
        CB = cbst
        say(f'   CB states: {len(cbst)} rows, {cb.player_id.nunique()} CBs')
    # versus table -> shadow rate per defense team-game, and receiver direct history vs defender team
    vs = F('facet_receiving_coverage_versus')
    if not len(vs):
        vs = next((F(os.path.basename(f)[:-8]) for f in glob.glob(f'{FLAT}/facet_receiving_coverage_*.parquet') if not re.search(r'receivers|defenders', f)), pd.DataFrame())
    SHADOW = None; DIRECT = None
    if len(vs) and dc is not None:
        vs = add_gidx(vs)
        vs = vs.merge(dc[['player_id', 'season', 'week', 'team_nv']].rename(columns={'player_id': 'coverage_player_id', 'team_nv': 'def_team'}), on=['coverage_player_id', 'season', 'week'], how='left')
        # shadow: per defense team-game, for the offense's most-targeted receiver, share of his targets handled by ONE defender
        per = vs.groupby(['def_team', 'season', 'week', 'gidx', 'player_id'], as_index=False).agg(t=('targets', 'sum'), tmax=('targets', 'max'))
        top = per.sort_values(['def_team', 'gidx', 't', 'player_id'], ascending=[True, True, False, True], kind='mergesort').groupby(['def_team', 'season', 'week', 'gidx'], as_index=False).first()   # deterministic tie-break
        top['shadow_share'] = top.tmax / top.t.replace(0, np.nan)
        top = top.rename(columns={'def_team': 'team_nv'})
        SHADOW = rolling_state(top, 'team_nv', ['shadow_share'], 'opp__cbx__')
        LEDGER += [dict(feature='opp__cbx__gp_prior', source='receiving/coverage versus', stat='row count', window='all prior', note='opponent team-games with versus rows before target'),
                   dict(feature='opp__cbx__gp_season', source='receiving/coverage versus', stat='row count', window='S', note='same, this season'),
                   dict(feature='meta__opp__cbx__state_gidx', source='receiving/coverage versus', stat='gidx', window='-', note='BOOKKEEPING, never a model input')]
        vk = 'receiving_coverage_versus'
        USE[('pivot_snaps_positions_weeks', 'offense')] = 'feature (alignment share from pivot)'
        for c in numcols(vs): USE[(vk, c)] = 'feature (shadow rate + direct history)' if c in ('targets', 'yards', 'receptions') else 'not_screen'
        # direct history: receiver vs this defensive team, cumulative prior (targets, yards, receptions)
        dh = vs.groupby(['player_id', 'def_team', 'gidx', 'season'], as_index=False).agg(targets=('targets', 'sum'), yards=('yards', 'sum'), receptions=('receptions', 'sum'))
        dh['pair'] = dh.player_id.astype(str) + '|' + dh.def_team.astype(str)
        dh = dh.sort_values(['pair', 'gidx'])
        g = dh.groupby('pair')
        dh['dir__games'] = g.cumcount() + 1
        for c in ('targets', 'yards', 'receptions'): dh[f'dir__{c}_per_game'] = g[c].cumsum() / dh['dir__games']
        DIRECT = dh[['pair', 'gidx', 'season', 'dir__games', 'dir__targets_per_game', 'dir__yards_per_game', 'dir__receptions_per_game']]
        say(f'   shadow team-games={len(top)}  direct pairs={dh.pair.nunique()}')

    # ---------- assemble per position group ----------
    def assemble(pos_list, tag):
        b = base[base.position.isin(pos_list)].reset_index(drop=True)
        parts = [b]
        for table, (poss, st, pre) in PSTATES.items():
            if not set(poss) & set(pos_list): continue
            parts.append(apply_state(b, st, 'player_id', 'player_id', pre))
        for table, (st, pre, key) in TSTATES.items():
            parts.append(apply_state(b, st, key, 'team_nv', pre))
        if SHADOW is not None: parts.append(apply_state(b, SHADOW, 'opponent', 'team_nv', 'opp__cbx__'))
        out = pd.concat(parts, axis=1)
        # projected covering CB (receivers only)
        if CB is not None and set(pos_list) & {'WR', 'TE', 'RB'}:
            slot_col = next((c for c in out.columns if re.search(r'p__aln__aln_slot_pct__L3', c)), None)
            if slot_col is None:
                slot_col = next((c for c in out.columns if re.search(r'p__rcv_sum__.*slot.*rate.*__L3|p__rcv_sum__rate_slot__L3|p__rcv_sum__slot_rate__L3', c)), None)
            cbx = []
            cbk = ['cb__grades_coverage_defense__L6', 'cb__yards_per_coverage_snap__L6', 'cb__qb_rating_against__L6', 'cb__coverage_snaps_per_target__L6']
            # latest CB state per (team, CB) strictly before each opponent team-game: build per team-gidx snapshot of its CBs
            cb_by_team = CB.sort_values('gidx')
            tg = out[['opponent', 'gidx']].drop_duplicates()
            snaps = []
            for opp, gi in tg.itertuples(index=False):
                c = cb_by_team[(cb_by_team.team_nv == opp) & (cb_by_team.gidx < gi)]
                if not len(c): continue
                c = c.sort_values('gidx').groupby('player_id').last()
                c = c[c.gidx >= gi - 120]                         # drop CBs not seen in ~a season
                sl_cb = c.sort_values('cb__slot_snaps__L3', ascending=False).head(1)
                out_cb = c.sort_values('cb__out_snaps__L3', ascending=False).head(2)
                row = {'opponent': opp, 'gidx': gi}
                for k in cbk:
                    row[f'opp__cbx__slot_{k[4:]}'] = sl_cb[k].mean() if len(sl_cb) else np.nan
                    row[f'opp__cbx__outside_{k[4:]}'] = out_cb[k].mean() if len(out_cb) else np.nan
                row['opp__cbx__slot_cb_snaps_L3'] = sl_cb['cb__slot_snaps__L3'].mean() if len(sl_cb) else np.nan
                row['opp__cbx__outside_cb_snaps_L3'] = out_cb['cb__out_snaps__L3'].mean() if len(out_cb) else np.nan
                snaps.append(row)
            if snaps:
                snaps = pd.DataFrame(snaps)
                out = out.merge(snaps, on=['opponent', 'gidx'], how='left')
                if slot_col:
                    s = (out[slot_col] / 100).clip(0, 1).fillna(0.35)
                    for k in cbk:
                        out[f'opp__cbx__proj_{k[4:]}'] = s * out[f'opp__cbx__slot_{k[4:]}'] + (1 - s) * out[f'opp__cbx__outside_{k[4:]}']
                for c in [c for c in out.columns if c.startswith('opp__cbx__') and 'shadow' not in c]:
                    LEDGER.append(dict(feature=c, source='defense/coverage + slot_coverage + pivot', stat=c, window='L3 usage / L6 quality',
                                       note='projected covering CBs of the opponent (top slot CB, top-2 outside CBs by prior snaps), blended by receiver slot share'))
            if DIRECT is not None:
                out['pair'] = out.player_id.fillna(-1).astype(int).astype(str) + '|' + out.opponent.astype(str)
                d = out[['pair', 'gidx']].reset_index().sort_values('gidx')
                m = pd.merge_asof(d, DIRECT.sort_values('gidx').rename(columns={'gidx': 'gidx_state', 'season': 'season_state'}), left_on='gidx', right_on='gidx_state', by='pair', allow_exact_matches=False)
                m = m.set_index('index').sort_index()
                for c in ['dir__games', 'dir__targets_per_game', 'dir__yards_per_game', 'dir__receptions_per_game']:
                    out[f'p__{c}'] = m[c].values
                    LEDGER.append(dict(feature=f'p__{c}', source='receiving/coverage versus', stat=c, window='all prior games vs this defense', note='receiver direct history vs opponent defenders'))
                out = out.drop(columns='pair')
        if SHADOW is not None:
            for c in [c for c in out.columns if 'shadow' in c]: LEDGER.append(dict(feature=c, source='receiving/coverage versus', stat='shadow_share', window=c.split('__')[-1], note='share of opposing WR1 targets handled by one defender'))
        fc = [c for c in out.columns if c.startswith(('p__', 'opp__', 'own__', 'ctx__'))]
        out[fc] = out[fc].astype('float32')
        missing = [c for c in fc if c not in {l['feature'] for l in LEDGER}]
        assert not missing, f'feature columns without ledger row: {missing[:10]}'
        if write_ledgers: out.to_parquet(f'{ROOT}/features_{out_tag}_{tag}.parquet', index=False)
        say(f'   features_{out_tag}_{tag}: rows={len(out)} feature cols={len(fc)}  by season: {out.groupby("season").size().to_dict()}')
        return out

    groups = {'QB': ['QB'], 'RB': ['RB'], 'WRTE': ['WR', 'TE']}
    outs = {tag: assemble(pos, tag) for tag, pos in groups.items() if only is None or tag in only}

    # ---------- ledgers ----------
    fl = pd.DataFrame(LEDGER).drop_duplicates('feature')
    if not write_ledgers: return outs
    fl.to_csv(f'{ROOT}/features_ledger_v4.csv', index=False)
    usedkeys = collections.defaultdict(list)
    for (k, c), how in USE.items(): usedkeys[k].append((c, how))
    def account(r):
        key, col, status = r['_key'], r['_col'], str(r[scol])
        for c, how in usedkeys.get(key, []):
            if c == col or c.split('__')[-1] == col or (key.startswith('rushing_direction') and c.startswith(col + '_')): return how
        if col in ID_COLS: return 'id_key'
        if re.match(r'^to screen', status): return 'to_screen_but_not_in_flat (check)'
        return f'excluded: {status}'
    led['feature_use'] = led.apply(account, axis=1)
    led.drop(columns=['_key', '_col']).to_csv(f'{ROOT}/pff_ledger_v4_accounted.csv', index=False)
    say('\n   PFF ledger accounting:'); say(led.feature_use.value_counts().to_string())
    say(f'   feature ledger rows: {len(fl)}')
    return outs


# ---------------- 1) copy inputs Drive -> local (the only Drive reads) ----------------
os.makedirs(f'{ROOT}/flat', exist_ok=True); os.makedirs(f'{ROOT}/nflverse', exist_ok=True)
def cp(src, dst):
    if os.path.exists(src) and (not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src)): shutil.copy(src, dst)
for f in glob.glob(f'{DRIVE}/flat/*.parquet'): cp(f, f'{ROOT}/flat/{os.path.basename(f)}')
for name in ('player_stats_week', 'schedules', 'injuries', 'snap_counts', 'players', 'rosters_weekly'):
    cp(f'{DRIVE}/nflverse/{name}.parquet', f'{ROOT}/nflverse/{name}.parquet')
for name in ('pff_ledger_v1.csv', 'pff_id_map_v1.csv'): cp(f'{DRIVE}/{name}', f'{ROOT}/{name}')
assert glob.glob(f'{ROOT}/flat/facet_*.parquet'), 'flat/ tables not found on Drive - run build_features_v3.py stage 1 first'
print('copied to local:', len(os.listdir(f'{ROOT}/flat')), 'flat tables')

# ---------------- 2) build (local) ----------------
t0 = time.time()
OUTS = stage2()
say(f'\nbuild done in {(time.time()-t0)/60:.1f} min')
open(f'{ROOT}/build_features_v4.txt', 'w').write('\n'.join(LOG))
del OUTS; gc.collect()

# ---------------- 3) leak tests (local) ----------------
OUT = []
def rep(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.append(s)
rng = np.random.default_rng(7)
FEATS = {tag: pd.read_parquet(f'{ROOT}/features_v4_{tag}.parquet') for tag in ('QB', 'RB', 'WRTE')}
def featcols(df): return [c for c in df.columns if c.startswith(('p__', 'opp__', 'own__', 'ctx__'))]

# ---------------- A: asof proof ----------------
rep('==== A) every state gidx < target gidx ====')
badA = 0
for tag, df in FEATS.items():
    for c in [c for c in df.columns if c.startswith('meta__') and c.endswith('state_gidx')]:
        v = df[c]; bad = int(((v >= df['gidx']) & v.notna()).sum()); badA += bad
        rep(f'   {tag:4s} {c:45s} rows={len(df)} with_state={int(v.notna().sum())} violations={bad}')
rep(f'   A RESULT: {"PASS" if badA == 0 else "FAIL"} ({badA} violations)')

# ---------------- B: hand recompute ----------------
rep('\n==== B) hand recompute of L3 / L6 / S from flat tables (gidx < target) ====')
CORE = [  # (features tag, feature prefix, flat table, key in flat, stat)
    ('WRTE', 'p__rcv_sum__', 'facet_receiving_summary', 'player_id', 'yards'),
    ('WRTE', 'p__rcv_sum__', 'facet_receiving_summary', 'player_id', 'targets'),
    ('RB',   'p__rsh_sum__', 'facet_rushing_summary',   'player_id', 'yards'),
    ('QB',   'p__pas_sum__', 'facet_passing_summary',   'player_id', 'yards'),
]
nB = badB = 0; maxdiff = 0.0
for tag, pre, table, key, stat in CORE:
    fl = add_gidx(pd.read_parquet(f'{FLAT}/{table}.parquet'))
    if stat not in fl: rep(f'   {table}.{stat} not in flat -> skipped'); continue
    fl[key] = fl[key].astype(int)
    df = FEATS[tag]; df = df[df.player_id.notna()]
    idx = rng.choice(len(df), size=min(75, len(df)), replace=False)
    for i in idx:
        r = df.iloc[i]; pid = int(r.player_id); g = int(r.gidx); s = int(r.season)
        h = fl[(fl[key] == pid) & (fl.gidx < g)].sort_values('gidx')
        hs = h[h.season == s]
        exp = {'L3': h[stat].tail(3).mean() if len(h) else np.nan, 'L6': h[stat].tail(6).mean() if len(h) else np.nan,
               'S': hs[stat].mean() if len(hs) else np.nan}
        for wn, e in exp.items():
            got = r.get(f'{pre}{stat}__{wn}', np.nan); nB += 1
            ok = (np.isnan(e) and np.isnan(got)) or (not np.isnan(e) and not np.isnan(got) and abs(e - got) <= 1e-3 * max(1, abs(e)))
            if not ok: badB += 1; rep(f'   MISMATCH {tag} pid={pid} gidx={g} {stat} {wn}: expected {e} got {got}')
            elif not np.isnan(e): maxdiff = max(maxdiff, abs(e - got))
# opponent aggregate check: defense/coverage yards SUM per team-game
fl = add_gidx(pd.read_parquet(f'{FLAT}/facet_defense_coverage.parquet')); fl['team_nv'] = fl.team.map(nv_team)
tg = fl.groupby(['team_nv', 'gidx', 'season'], as_index=False)['yards'].sum()
df = FEATS['WRTE']; c = 'opp__def_cov__yards__L3'
if c in df:
    for i in rng.choice(len(df), size=75, replace=False):
        r = df.iloc[i]; h = tg[(tg.team_nv == r.opponent) & (tg.gidx < r.gidx)].sort_values('gidx')
        e = h.yards.tail(3).mean() if len(h) else np.nan; got = r[c]; nB += 1
        ok = (np.isnan(e) and np.isnan(got)) or (not np.isnan(e) and abs(e - got) <= 1e-3 * max(1, abs(e)))
        if not ok: badB += 1; rep(f'   MISMATCH opp {r.opponent} gidx={int(r.gidx)} L3 yards allowed: expected {e} got {got}')
rep(f'   B RESULT: {"PASS" if badB == 0 else "FAIL"} ({nB} values checked, {badB} mismatches, max abs diff {maxdiff:.4g})')

# ---------------- C: mutation ----------------
rep('\n==== C) mutation test: corrupt own+future games, rebuild, compare ====')
base_df = FEATS['WRTE']; base_df = base_df[base_df.player_id.notna() & (base_df.season >= 2024)]
# picks: all from ONE target week G, so every mutated row is at gidx >= G for every pick (a mutation made for one pick
# can never sit in another pick's past)
G = int(base_df[base_df.season == base_df.season.max()].gidx.median())
pool = base_df[base_df.gidx == G]
picks = pool.sample(min(40, len(pool)), random_state=7)[['gsis_id', 'player_id', 'gidx', 'opponent', 'team']].reset_index(drop=True)
picks['player_id'] = picks.player_id.astype(int)
rep(f'   picks: {len(picks)} player-games, all target gidx={G}')
flat_tables = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in glob.glob(f'{FLAT}/*.parquet')}
def mutated(direction):
    """direction='future': rows with gidx >= target (own game + later); 'past': rows with gidx < target.
       Touches: the picked player's own rows in every table; the opponent's defender/team rows in defense & team tables."""
    out = {}; touched = 0
    for name, df in flat_tables.items():
        d = df.copy()
        if 'season' not in d or 'week' not in d: out[name] = d; continue
        g = gidx_of(d.season.astype(int), d.week.astype(int)); mask = pd.Series(False, index=d.index)
        is_def = bool(re.search(r'defense|team_|coverage_defenders', name))
        for _, p in picks.iterrows():
            cond = (g >= p.gidx) if direction == 'future' else (g < p.gidx)
            if 'player_id' in d and not is_def: mask |= cond & (d.player_id.astype('Int64') == p.player_id)
            if is_def and 'team' in d: mask |= cond & (d.team.map(nv_team) == p.opponent)
            if is_def and 'abbreviation' in d: mask |= cond & (d.abbreviation.map(nv_team) == p.opponent)
        nc = numcols(d); touched += int(mask.sum())
        d.loc[mask, nc] = d.loc[mask, nc] * 3 + 1000
        out[name] = d
    rep(f'   mutated {touched} flat rows ({direction})')
    return out
key = ['gsis_id', 'gidx']
def compare(new):
    a = FEATS['WRTE'].merge(picks[key], on=key).set_index(key).sort_index()
    b = new['WRTE'].merge(picks[key], on=key).set_index(key).sort_index()
    fc = [c for c in featcols(a) if c in b]
    a, b = a[fc].astype(float), b[fc].astype(float)
    same = ((a == b) | (a.isna() & b.isna()))
    return len(fc), same.all(axis=None), [c for c in fc if not same[c].all()]
t0 = time.time()
import gc
PICKED = FEATS['WRTE'].merge(picks[key], on=key)
def compare(new):
    a = PICKED.set_index(key).sort_index()
    b = new['WRTE'].merge(picks[key], on=key).set_index(key).sort_index()
    fc = [c for c in featcols(a) if c in b]
    a, b = a[fc].astype(float), b[fc].astype(float)
    same = ((a == b) | (a.isna() & b.isna()))
    return len(fc), same.all(axis=None), [c for c in fc if not same[c].all()]
mut = mutated('future'); new = stage2(flat_override=mut, out_tag='leaktest', write_ledgers=False, only=('WRTE',)); del mut; gc.collect()
n, allsame, diff = compare(new)
rep(f'   corrupt OWN+FUTURE games of 40 players & their opponents: {n} feature cols compared, changed={len(diff)} -> {"PASS" if allsame else "FAIL"}')
if diff: rep('   changed columns (LEAK):', diff[:30])
del new; gc.collect()
mut = mutated('past'); new = stage2(flat_override=mut, out_tag='leaktest', write_ledgers=False, only=('WRTE',)); del mut; gc.collect()
n, allsame, diff = compare(new)
del new; gc.collect()
rep(f'   positive control, corrupt PAST games: changed={len(diff)}/{n} -> {"PASS (test can see changes)" if len(diff) > 0.5 * n else "FAIL (test is blind)"}')
rep(f'   C took {(time.time()-t0)/60:.1f} min')

# ---------------- D: first-game rows ----------------
rep('\n==== D) first-ever row per player: all p__ features NaN ====')
for tag, df in FEATS.items():
    first = df.sort_values('gidx').groupby('gsis_id').head(1)
    pc = [c for c in featcols(first) if c.startswith('p__')]
    nn = first[pc].notna().sum(axis=1)
    rep(f'   {tag:4s} first rows={len(first)} rows with any p__ value={int((nn > 0).sum())} -> {"PASS" if (nn == 0).all() else "CHECK (player has PFF games in earlier season not in nflverse base, or id map issue)"}')

# ---------------- E: target sanity ----------------
rep('\n==== E) no feature ~identical to a target ====')
worst = []
for tag, df in FEATS.items():
    fc = featcols(df)
    for t in TARGETS:
        if df[t].std() == 0: continue
        cors = df[fc].corrwith(df[t]).abs().sort_values(ascending=False)
        worst.append((tag, t, cors.index[0], round(float(cors.iloc[0]), 3)))
for w in worst: rep(f'   {w[0]:4s} {w[1]:16s} top |corr| feature: {w[2]:55s} {w[3]}')
rep(f'   E RESULT: {"PASS" if all(w[3] < 0.95 for w in worst) else "FAIL: a feature is a copy of the target"}')

open(f'{ROOT}/leak_tests_v4.txt', 'w').write('\n'.join(OUT))

# ---------------- 4) copy outputs local -> Drive (the only Drive writes) ----------------
for name in ('features_v4_QB.parquet', 'features_v4_RB.parquet', 'features_v4_WRTE.parquet', 'features_ledger_v4.csv',
             'pff_ledger_v4_accounted.csv', 'build_features_v4.txt', 'leak_tests_v4.txt'):
    shutil.copy(f'{ROOT}/{name}', f'{DRIVE}/{name}')
print('\nSaved to My Drive/PFF: features_v4_{QB,RB,WRTE}.parquet, features_ledger_v4.csv, pff_ledger_v4_accounted.csv, build_features_v4.txt, leak_tests_v4.txt')
