# LIVE BOARD v1 - the locked rules in one script. MODE='TEST' grades 2026 weeks 3-5; MODE='BOARD' builds the week set in WEEKS with no actuals.
# Rules (all from the weeks 3-5 sweeps):
#   WR/TE  : Loeb v7 read (role tiers, leak/marriage by alignment, man/zone fit, fades, WR1-vs-elite-CB -> WR2 promote, injuries). Favored rung in ring;
#            receptions rung <= L4 median-1. Second rung on score>=3 marriage legs.
#   QB pass: starter (most attempts, not Out), favored rung in ring that is >= 200 and <= L4 median-15, and (game total >= 47 OR offense efficient vs the shell).
#   QB rush: mobile QB (>=10 rush yds/g) and (opponent man-shell top-12 OR opponent QB rush yds allowed worst-8). Rung = one alt below main (>= -160).
#   RB rush: lead back (top carry share L3, >= .40) and 2 of {opponent light-box rank <= 8, opponent missed-tackle rate rank <= 12, back's YPC >= 4.5}.
#            Rung = one alt below main (>= -160); main line shown alongside.
#   Ring = DK rungs priced >= -160. Everything is from games strictly before the week being built.
MODE='BOARD'                      # 'TEST' or 'BOARD'
WEEKS=[202603,202604,202605] if MODE=='TEST' else [202610]
import os, re, glob, unicodedata, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from google.colab import drive; drive.mount('/content/drive'); D='/content/drive/MyDrive/PFF'
TEST=WEEKS; PRIOR_K=4; RING=-160; BOTN=10
PFF2NV={'ARZ':'ARI','BLT':'BAL','CLV':'CLE','HST':'HOU','LAR':'LA','SL':'LA','SD':'LAC','OAK':'LV','JAC':'JAX'}
def nv(t): return PFF2NV.get(t,t)
def norm(n):
    n=unicodedata.normalize('NFKD',str(n)).encode('ascii','ignore').decode().lower(); n=re.sub(r'\b(jr|sr|ii|iii|iv|v)\b','',n); return re.sub(r'[^a-z]','',n)
def gidx(df): df=df.copy(); df['gidx']=df.season.astype(int)*100+df.week.astype(int); return df
def F(name):
    f=f'{D}/flat/{name}.parquet'; assert os.path.exists(f), f'missing {f}'; df=pd.read_parquet(f); return gidx(df[df.season.isin([2025,2026])])
def pick(df,*pats):
    for p in pats:
        c=[x for x in df.columns if re.fullmatch(p,x)]
        if c: return c[0]
    raise KeyError(pats)
# ---------------- inputs ----------------
RS=F('facet_receiving_summary'); SC=F('facet_receiving_scheme'); RU=F('facet_rushing_summary'); TD=F('team_tendencies')
PD=F('facet_passing_detail'); PD['tm']=PD.team.map(nv)
DR=F('facet_defense_run'); DR['tm']=DR.team.map(nv)
RS['tm']=RS.team.map(nv); SC['tm']=SC.team.map(nv); RU['tm']=RU.team.map(nv)
tcol=pick(TD,'abbreviation','team'); TD['tm']=TD[tcol].map(nv)
import sys, subprocess
try: import nflreadpy as nfl
except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','nflreadpy']); import nflreadpy as nfl
PS=nfl.load_player_stats([2025,2026]).to_pandas(); PS=gidx(PS); print('nflverse player stats through', PS.gidx.max())
# ---- data currency check: everything must reach the week before the one being built ----
NEED=max(WEEKS)-1
print('\nDATA CURRENCY (need through',NEED,'):')
for nm,df in (('facet_receiving_summary',RS),('facet_receiving_scheme',SC),('facet_rushing_summary',RU),('team_tendencies',TD),('facet_passing_detail',PD),('facet_defense_run',DR),('nflverse player_stats',PS)):
    mx=int(df.gidx.max()); print(f"   {nm:26s} through {mx}  {'OK' if mx>=NEED else '<<< STALE - missing week(s) '+str(list(range(mx+1,NEED+1)))}")

if 'season_type' in PS: PS=PS[PS.season_type=='REG']
PS=PS.rename(columns={('team' if 'team' in PS else 'recent_team'):'tm',('player_id' if 'player_id' in PS else 'gsis_id'):'gsis_id'})
for c in ['targets','receptions','receiving_yards','carries','rushing_yards','passing_yards','attempts']: PS[c]=pd.to_numeric(PS[c],errors='coerce').fillna(0)
PS['nk']=PS.player_display_name.map(norm); PS['pg']=PS.position.replace({'FB':'RB','HB':'RB'})
# run scheme fit inputs: pbp run location buckets + FTN box counts (prior games only, applied at gidx<g)
PBP=nfl.load_pbp([2025,2026]).to_pandas(); PBP=PBP[(PBP.play_type=='run')&PBP.run_location.notna()&(PBP.season_type=='REG')].copy(); PBP=gidx(PBP)
PBP['bucket']=np.where(PBP.run_gap=='end','edge',np.where(PBP.run_gap=='tackle','tackle',np.where(PBP.run_gap=='guard','guard','middle'))); PBP['rushing_yards']=pd.to_numeric(PBP.rushing_yards,errors='coerce').fillna(0)
PBP=PBP.rename(columns={'posteam':'off','defteam':'def'})
try:
    FTN=nfl.load_ftn_charting([2025,2026]).to_pandas(); FTN=FTN.rename(columns={'nflverse_play_id':'play_id','nflverse_game_id':'game_id'})
    PBP=PBP.merge(FTN[['game_id','play_id','n_defense_box']],on=['game_id','play_id'],how='left'); print('ftn box joined:',PBP.n_defense_box.notna().mean().round(2),'| pbp through',int(PBP.gidx.max()),'| ftn through',int(PBP[PBP.n_defense_box.notna()].gidx.max()))
except Exception as e: PBP['n_defense_box']=np.nan; print('ftn unavailable:',e)
PBP['light']=(PBP.n_defense_box<=6).astype(float).where(PBP.n_defense_box.notna())
def run_fit(g):
    r=PBP[PBP.gidx<g]; out={}
    for yr,tag in ((2026,'cur'),(2025,'prev')):
        x=r[r.season==yr]
        d=x.groupby(['def','bucket']).rushing_yards.agg(['sum','size']); d=(d['sum']/d['size'].clip(lower=1)).unstack()
        for b in ['edge','tackle','guard','middle']: out[f'd_ypc_{b}_{tag}']=d.get(b)
        o=x.groupby(['off','bucket']).size().unstack(fill_value=0); o=o.div(o.sum(axis=1),axis=0)
        lg=o.mean()
        for b in ['edge','tackle','guard','middle']: out[f'o_share_{b}_{tag}']=o.get(b); out[f'o_xs_{b}_{tag}']=o.get(b)-lg.get(b,0)   # share minus league average
        oy=x.groupby(['off','bucket']).rushing_yards.agg(['sum','size']); oy=(oy['sum']/oy['size'].clip(lower=1)).unstack()
        for b in ['edge','tackle','guard','middle']: out[f'o_ypc_{b}_{tag}']=oy.get(b)
        out[f'd_light_{tag}']=x.groupby('def').light.mean()
        out[f'd_n_{tag}']=x.groupby('def').gidx.nunique()
    df=pd.DataFrame(out); n=df.get('d_n_cur',pd.Series(0,index=df.index)).fillna(0)
    B=pd.DataFrame(index=df.index)
    for c in [c[:-4] for c in df.columns if c.endswith('_cur')]:
        B[c]=blend(df[f'{c}_cur'].values.astype(float),df.get(f'{c}_prev',pd.Series(np.nan,index=df.index)).values.astype(float),n.values)
    for c in B.columns: B[c+'_rk']=B[c].rank(ascending=False,method='min')
    return B
# shadow share faced (opponent's L6 shadow rate), strictly prior, from the feature table rows of the test weeks
import pyarrow.parquet as pq
_cols=pq.read_schema(f'{D}/features_v4_WRTE.parquet').names
FW=pd.read_parquet(f'{D}/features_v4_WRTE.parquet',columns=[c for c in _cols if c in('player_id','gidx','team','opponent') or c.startswith('opp__cbx__shadow_share') or c.startswith('opp__cbx__outside_grades_coverage_defense')])
cbc=[c for c in FW.columns if c.startswith('opp__cbx__outside_grades_coverage_defense')]; FW['cbgrade']=FW[cbc].mean(axis=1) if cbc else np.nan
CBG={(int(r.gidx),r.opponent):r.cbgrade for r in FW.dropna(subset=['cbgrade']).drop_duplicates(['gidx','opponent']).itertuples()}; print('cb grade states:',len(CBG))
shc=[c for c in FW.columns if c.startswith('opp__cbx__shadow_share')]; FW['shadow']=FW[shc].mean(axis=1) if shc else np.nan
SHADOW={(int(r.gidx),r.opponent):r.shadow for r in FW.dropna(subset=['shadow']).drop_duplicates(['gidx','opponent']).itertuples()}
print('shadow states:',len(SHADOW))
_n=sum(1 for k in CBG if k[0]==max(WEEKS)); print(f'   CB grade / shadow states for week {max(WEEKS)}: {_n} teams', '' if _n>=28 else '<<< features_v4_WRTE has no rows for this week - run the weekly prep first or the WR1-vs-elite-CB fade is silently off')

INJ=nfl.load_injuries([2026]).to_pandas(); INJ=gidx(INJ); INJ['nk']=INJ[('full_name' if 'full_name' in INJ else 'player_name')].map(norm)
pr=INJ.practice_status.fillna('').astype(str).str.lower() if 'practice_status' in INJ else pd.Series('',index=INJ.index)
OUT=set(zip(INJ[INJ.report_status.isin(['Out','Doubtful'])].gidx,INJ[INJ.report_status.isin(['Out','Doubtful'])].nk))
q=INJ[INJ.report_status=='Questionable']; qdnp=q[pr.loc[q.index].str.contains('did not|dnp')]; qlim=q[pr.loc[q.index].str.contains('limited')]
OUT|=set(zip(qdnp.gidx,qdnp.nk)); QLIM=set(zip(qlim.gidx,qlim.nk))
print('out/doubtful/questionable-DNP:',len(OUT),'| questionable-limited:',len(QLIM),'| injury report through',int(INJ.gidx.max()))
if MODE=='BOARD': print(f'   week {max(WEEKS)} injury rows: {int((INJ.gidx==max(WEEKS)).sum())}  (final statuses land Fri/Sat - rerun before betting)')
try: SCH=nfl.load_schedules([2025,2026]).to_pandas(); print('schedules: live nflverse')
except Exception as e: SCH=pd.read_parquet(f'{D}/nflverse/schedules.parquet'); print('schedules: Drive parquet (live load failed:',e,')')
SCH=gidx(SCH); SCH=SCH[SCH.season.isin([2025,2026])]
DCR={}; DCN={}; DCMODE=False
try:
    _DC=nfl.load_depth_charts([2026]).to_pandas(); print('depth chart columns:',list(_DC.columns))
    _DC=_DC[_DC.pos_abb=='WR'].copy(); _DC['nk']=_DC.player_name.map(norm); _DC['day']=_DC.dt.astype(str).str[:10]; _DC['tm']=_DC.team.replace({'LAR':'LA','WSH':'WAS','JAC':'JAX','LVR':'LV'}).map(nv); _DC['pos_rank']=pd.to_numeric(_DC.pos_rank,errors='coerce').fillna(99)
    _S=SCH[SCH.season==2026]; _first=_S.groupby('gidx').gameday.min().astype(str).to_dict()
    for _g in WEEKS:
        _d=_DC[_DC.day<_first.get(_g,'9999')]
        if _d.empty: continue
        _d=_d[_d.dt==_d.groupby('tm').dt.transform('max')]
        for _r in _d.itertuples(): DCR[(_g,_r.tm,_r.nk)]=min(int(_r.pos_rank),DCR.get((_g,_r.tm,_r.nk),99)); DCN[_r.nk]=_r.player_name
    print('depth chart snapshot found for weeks',sorted(set(k[0] for k in DCR)),f'| teams in week {max(WEEKS)%100}:',len(set(k[1] for k in DCR if k[0]==max(WEEKS))))
except Exception as _e: print('DEPTH CHART LOAD FAILED - DEPTH options fall back to last-4 targets:',_e)
def T4(nk,g):
    h=PS[(PS.nk==nk)&(PS.gidx<g)&(PS.season==2026)].sort_values('gidx').targets.values[-4:]; return float(h.mean()) if len(h) else 0.0
_w=SCH[SCH.gidx==max(WEEKS)]; print(f'week {max(WEEKS)}: {len(_w)} games, spreads missing {int(_w.spread_line.isna().sum())}, totals missing {int(_w.total_line.isna().sum())}')
if 'game_type' in SCH: SCH=SCH[SCH.game_type=='REG']
G=pd.concat([SCH.assign(tm=SCH.home_team,opp=SCH.away_team,spread=-SCH.spread_line),SCH.assign(tm=SCH.away_team,opp=SCH.home_team,spread=SCH.spread_line)])[['gidx','season','week','tm','opp','spread','total_line']]
OPP={(r.gidx,r.tm):r.opp for r in G.itertuples()}
RS['opp']=[OPP.get((g,t)) for g,t in zip(RS.gidx,RS.tm)]; RU['opp']=[OPP.get((g,t)) for g,t in zip(RU.gidx,RU.tm)]; PS['opp']=[OPP.get((g,t)) for g,t in zip(PS.gidx,PS.tm)]
MK={'player_reception_yds_alternate':'receiving_yards','player_receptions_alternate':'receptions','player_rush_yds_alternate':'rushing_yards','player_pass_yds_alternate':'passing_yards'}
L=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{D}/lines/alt_lines_wk*_live*.parquet'))],ignore_index=True)
L=L[L.side=='Over'].copy(); L['market']=L.market.map(MK); L=L.dropna(subset=['market']); L['nk']=L.player.map(norm); L['gidx']=L.season*100+L.week
p=L.price.astype(float); L['imp']=np.where(p<0,-p/(-p+100),100/(p+100)); L=L.drop_duplicates(['gidx','nk','market','point'])
print('lines:',L.groupby('gidx').size().to_dict()); assert max(WEEKS) in set(L.gidx), f'no DK lines file for {max(WEEKS)} - run the line pull first'
# alignment buckets per receiver-game (PFF rates), targets allocated by alignment
RS['slot_r']=RS.slot_rate.fillna(0)/100 if RS.slot_rate.max()>1.5 else RS.slot_rate.fillna(0)
RS['wide_r']=RS.wide_rate.fillna(0)/100 if RS.wide_rate.max()>1.5 else RS.wide_rate.fillna(0)
RS['inl_r']=RS.inline_rate.fillna(0)/100 if RS.inline_rate.max()>1.5 else RS.inline_rate.fillna(0)
RS['bf_r']=(1-RS.slot_r-RS.wide_r-RS.inl_r).clip(0,1)
RS.loc[RS.position=='HB','bf_r']=RS.loc[RS.position=='HB',['slot_r','wide_r','inl_r']].sum(axis=1).rsub(1).clip(0,1)
for a in ['slot','wide','inl','bf']: RS[f't_{a}']=RS.targets.fillna(0)*RS[f'{a}_r']
# ---------------- blended prior-week aggregates ----------------
def blend(cur,prev,ncur,k=PRIOR_K):
    """season-to-date 2026 shrunk toward 2025 full season: (n*cur + k*prev)/(n+k); prev may be NaN"""
    prev=np.where(np.isnan(prev),cur,prev); return (ncur*cur+k*prev)/(ncur+k)
def team_rates(g):
    """per team through gidx<g: defense & offense alignment target shares, coverage, run tendencies, position production allowed"""
    r=RS[RS.gidx<g]; out={}
    for side,key in (('def','opp'),('off','tm')):
        for yr,tag in ((2026,'cur'),(2025,'prev')):
            x=r[r.season==yr].groupby(key)[['t_slot','t_wide','t_inl','t_bf','targets']].sum()
            for a in ['slot','wide','inl','bf']: out[f'{side}_{a}_{tag}']=(x[f't_{a}']/x.targets.clip(lower=1))
            out[f'{side}_n_{tag}']=r[(r.season==yr)].groupby(key).gidx.nunique()
    T=TD[TD.gidx<g]
    def tcol_(pat):
        c=[x for x in T.columns if re.search(pat,x)]; return c[0] if c else None
    cols={'man':tcol_(r'defense_passing__manCoveragePct$'),'zone':tcol_(r'defense_passing__zoneCoveragePct$'),'press':tcol_(r'defense_passing__pressureRate$'),
          'rsucc_al':tcol_(r'defense_rushing__rushSuccessRateAllowed$'),'ypc_al':tcol_(r'defense_rushing__designedYardsPerCarryAllowed$'),'xrun_al':tcol_(r'defense_rushing__explosiveRunRateAllowed$'),
          'gap_al':tcol_(r'defense_opponent_tendencies__gapRunPctAgainst$'),'zone_al':tcol_(r'defense_opponent_tendencies__zoneRunPctAgainst$'),
          'o_gap':tcol_(r'offense_rushing__gapRunPct$'),'o_zone':tcol_(r'offense_rushing__zoneRunPct$'),'o_rsucc':tcol_(r'offense_rushing__rushSuccessRate$'),'o_runoe':tcol_(r'offense_rushing__runRateOe$'),
          'o_runrate':tcol_(r'offense_rushing__runPlayPct$'),'o_tsRB':tcol_(r'offense_passing__targetShareRB$'),'o_tsTE':tcol_(r'offense_passing__targetShareTE$'),'o_tsWR':tcol_(r'offense_passing__targetShareWR$'),'o_screen':tcol_(r'offense_passing__screenRate$')}
    for k,c in cols.items():
        if c is None: continue
        for yr,tag in ((2026,'cur'),(2025,'prev')): out[f'{k}_{tag}']=T[T.season==yr].groupby('tm')[c].mean()
    P=PS[PS.gidx<g]
    for yr,tag in ((2026,'cur'),(2025,'prev')):
        x=P[P.season==yr]; gpg=x.groupby('opp').gidx.nunique().clip(lower=1)
        for pos in ['WR','TE','RB']:
            y=x[x.pg==pos].groupby('opp')[['receiving_yards','receptions']].sum()
            out[f'al_{pos}_ryds_{tag}']=y.receiving_yards/gpg; out[f'al_{pos}_rec_{tag}']=y.receptions/gpg
        y=x[x.pg=='RB'].groupby('opp').rushing_yards.sum(); out[f'al_RB_rush_{tag}']=y/gpg
        y=x[x.pg=='QB'].groupby('opp').rushing_yards.sum(); out[f'al_QB_rush_{tag}']=y/gpg
    S_=SC[SC.gidx<g].copy(); S_['tm']=S_.team.map(nv)
    for yr,tag in ((2026,'cur'),(2025,'prev')):
        x=S_[S_.season==yr].groupby('tm').agg(mr=('man_routes','sum'),my=('man_yards','sum'),zr=('zone_routes','sum'),zy=('zone_yards','sum'))
        out[f'o_man_yprr_{tag}']=x.my/x.mr.clip(lower=1); out[f'o_zone_yprr_{tag}']=x.zy/x.zr.clip(lower=1)
        q=P[(P.season==yr)&(P.pg=='QB')].groupby('opp').agg(py=('passing_yards','sum'),gp=('gidx','nunique')); out[f'al_pass_yds_{tag}']=q.py/q.gp.clip(lower=1)
    dr=DR[DR.gidx<g]
    for yr,tag in ((2026,'cur'),(2025,'prev')):
        d=dr[dr.season==yr].groupby('tm').agg(mt=('missed_tackles','sum'),tk=('tackles','sum')); out[f'd_miss_tkl_{tag}']=d.mt/(d.mt+d.tk).clip(lower=1)
    df=pd.DataFrame(out); n=df.get('def_n_cur',pd.Series(0,index=df.index)).fillna(0)
    B=pd.DataFrame(index=df.index)
    for c in [c[:-4] for c in df.columns if c.endswith('_cur')]:
        B[c]=blend(df[f'{c}_cur'].values.astype(float),df.get(f'{c}_prev',pd.Series(np.nan,index=df.index)).values.astype(float),n.values)
    for c in B.columns: B[c+'_rk']=B[c].rank(ascending=False,method='min')     # 1 = highest
    return B
def player_state(g):
    r=RS[RS.gidx<g]; s=SC[SC.gidx<g]
    def agg(x):
        d=pd.DataFrame({'routes':x.routes.sum(),'targets':x.targets.sum(),'rec':x.receptions.sum(),'yds':x.yards.sum(),
                        'slot':(x.slot_r*x.routes).sum()/max(x.routes.sum(),1),'wide':(x.wide_r*x.routes).sum()/max(x.routes.sum(),1),
                        'inl':(x.inl_r*x.routes).sum()/max(x.routes.sum(),1),'bf':(x.bf_r*x.routes).sum()/max(x.routes.sum(),1),'games':x.gidx.nunique()},index=[0])
        return d.iloc[0]
    cur=r[r.season==2026].groupby(['player_id','tm']).apply(agg).reset_index(); cur=cur.sort_values('games').drop_duplicates('player_id',keep='last')
    last=r.sort_values('gidx').drop_duplicates('player_id',keep='last')[['player_id','player','position','tm']]
    cur=cur.drop(columns='tm').merge(last,on='player_id',how='right').fillna({'routes':0,'targets':0,'games':0})
    # team target share this season
    tt=r[r.season==2026].groupby('tm').targets.sum(); cur['tshare']=cur.targets/cur.tm.map(tt).clip(lower=1)
    cur['tprr']=cur.targets/cur.routes.clip(lower=1); cur['route_rate']=cur.routes/cur.games.clip(lower=1)
    # man/zone splits: 2026-to-date blended with 2025
    def mz(yr):
        x=s[s.season==yr].groupby('player_id').agg(mr=('man_routes','sum'),mt=('man_targets','sum'),my=('man_yards','sum'),zr=('zone_routes','sum'),zt=('zone_targets','sum'),zy=('zone_yards','sum'))
        return pd.DataFrame({'man_tprr':x.mt/x.mr.clip(lower=1),'man_yprr':x.my/x.mr.clip(lower=1),'zone_tprr':x.zt/x.zr.clip(lower=1),'zone_yprr':x.zy/x.zr.clip(lower=1),'mr':x.mr,'zr':x.zr})
    a,b=mz(2026),mz(2025); m=a.join(b,how='outer',rsuffix='_p')
    for c in ['man_tprr','man_yprr','zone_tprr','zone_yprr']:
        n=m[['mr','zr']].sum(axis=1).fillna(0)/40.0   # ~40 routes = one game of weight
        m[c]=blend(m[c].fillna(m[c+'_p']).values.astype(float),m[c+'_p'].values.astype(float),n.values)
    cur=cur.merge(m[['man_tprr','man_yprr','zone_tprr','zone_yprr']].reset_index(),on='player_id',how='left')
    # carries: last 3 games share of team RB carries
    u=RU[(RU.gidx<g)&(RU.season==2026)]; last3=sorted(u.gidx.unique())[-3:]; u=u[u.gidx.isin(last3)]
    tc=u.groupby('tm').attempts.sum(); cs=u.groupby(['player_id','tm']).attempts.sum().reset_index(); cs['cshare']=cs.attempts/cs.tm.map(tc).clip(lower=1)
    u6=RU[(RU.gidx<g)&(RU.season==2026)]       # season-to-date for efficiency reads
    yc=u6.groupby('player_id').agg(yco=('yards_after_contact','sum'),att=('attempts','sum'),yds=('yards','sum'),brk=('breakaway_yards','sum'),ba=('breakaway_attempts','sum'))
    yc['yco_att']=yc.yco/yc.att.clip(lower=1); yc['ypc_p']=yc.yds/yc.att.clip(lower=1); yc['brk_pct']=yc.ba/yc.att.clip(lower=1)
    cs=cs.merge(yc[['yco_att','ypc_p','brk_pct']].reset_index(),on='player_id',how='left')
    cur=cur.merge(cs[['player_id','cshare','yco_att','ypc_p','brk_pct']],on='player_id',how='left'); cur['cshare']=cur.cshare.fillna(0)
    cur['nk']=cur.player.map(norm); return cur
RSq={norm(p):i for p,i in zip(RU[RU.position=='QB'].player,RU[RU.position=='QB'].player_id)}
def qb_blitz(pid,g):
    x=PD[(PD.player_id==pid)&(PD.gidx<g)]
    if x.empty: return np.nan,np.nan
    b=x.blitz_attempts.sum(); nb=x.no_blitz_attempts.sum() if 'no_blitz_attempts' in x else np.nan
    ypa_b=x.blitz_yards.sum()/max(b,1) if 'blitz_yards' in x else np.nan; ypa_nb=x.no_blitz_yards.sum()/max(nb,1) if 'no_blitz_yards' in x else np.nan
    return ypa_b,ypa_nb
def last4(nk,stat,g):
    h=PS[(PS.nk==nk)&(PS.gidx<g)].sort_values('gidx')[stat].values[-4:]; return (np.median(h) if len(h) else np.nan),len(h)
# ---------------- the read ----------------
def run(TOPN, verbose=True):
    global LEGS
    LEGS=[]
    for g in TEST:
        T=team_rates(g); P=player_state(g); RF=run_fit(g); Lg=L[L.gidx==g]; games=G[(G.gidx==g)]
        P['out']=[(g,nk) in OUT for nk in P.nk]
        # WR1/TE1 out -> his season targets redistributed to teammates in proportion to their share (tshare_adj); also drop him from reads
        for tm_,grp in P.groupby('tm'):
            o=grp[grp.out]; keep=grp[~grp.out]
            if len(o) and o.tshare.max()>=0.15 and keep.tshare.sum()>0:
                P.loc[keep.index,'tshare']=keep.tshare*(1+o.tshare.sum()/keep.tshare.sum()); P.loc[keep.index,'targets']=keep.targets*(1+o.tshare.sum()/keep.tshare.sum())
        P=P[~P.out]
        _rb=P.position.isin(['HB','RB']); _S=P[_rb].groupby('tm').cshare.transform('sum').clip(lower=1e-9)
        P.loc[_rb,'cshare']=(P.loc[_rb,'cshare']/_S).clip(upper=1.0)        # backs who are Out hand their carries to the backs who remain -> lead back recomputed
        print(f'\n==== week {g}: teams {len(T)} players {len(P)} lines {len(Lg)}')
        for _,gm in games.iterrows():
            tm,opp=gm.tm,gm.opp
            if tm not in T.index or opp not in T.index: continue
            Dd,Oo=T.loc[opp],T.loc[tm]
            shell='man' if Dd.get('man_rk',99)<=TOPN else ('zone' if Dd.get('zone_rk',99)<=TOPN else 'bal')
            # --- pass catchers ---
            TW=(P[(P.tm==tm)&(P.position=='WR')].sort_values('tshare',ascending=False) if not DCMODE else P[(P.tm==tm)&(P.position=='WR')].assign(_dc=lambda d:[DCR.get((g,tm,n),99) for n in d.nk],_t4=lambda d:[T4(n,g) for n in d.nk]).sort_values(['_dc','_t4'],ascending=[True,False])); wr_rank={nk:i+1 for i,nk in enumerate(TW.nk)}
            cbg=CBG.get((g,opp),np.nan); shadow=SHADOW.get((g,opp),0)
            elite_cb=(not np.isnan(cbg) and cbg>=75) or shadow>=0.45           # a corner the WR1 has to beat
            for _,pl in P[(P.tm==tm)&(P.position.isin(['WR','TE','HB','RB']))&(P.games>=2)].iterrows():
                pos='RB' if pl.position in('HB','RB') else pl.position
                tpg=pl.targets/max(pl.games,1)
                role=('RB' if pos=='RB' else 'TE' if pos=='TE' else 'SLOT' if pl.slot>=0.5 else f'WR{min(wr_rank.get(pl.nk,3),3)}')
                vol={'WR1':True,'WR2':tpg>=5,'WR3':tpg>=5,'SLOT':tpg>=5,'TE':tpg>=5,'RB':tpg>=4}[role]
                aligns=[a for a,v in (('slot',pl.slot),('wide',pl.wide),('inl',pl.inl),('bf',pl.bf)) if v>=0.35] or [max([('slot',pl.slot),('wide',pl.wide),('inl',pl.inl),('bf',pl.bf)],key=lambda x:x[1])[0]]
                prod=int(Dd[f'al_{pos}_ryds_rk']<=TOPN or Dd[f'al_{pos}_rec_rk']<=TOPN)
                mt,zt=np.nan_to_num(pl.man_tprr),np.nan_to_num(pl.zone_tprr)
                man_guy=(mt>=0.22) or (mt>=0.9*zt and pl.man_yprr>=1.5); zone_guy=(zt>=0.20) or (zt>=0.9*mt) or any(a in('slot','inl','bf') for a in aligns)
                fit=int(man_guy if shell=='man' else zone_guy if shell=='zone' else (man_guy or zone_guy))
                if not (vol and fit): continue
                for al in aligns:
                    marry=int(Dd[f'def_{al}_rk']<=TOPN and Oo[f'off_{al}_rk']<=TOPN); leak=int(Dd[f'def_{al}_rk']<=TOPN)
                    promote=int(role=='WR2' and elite_cb and shell!='zone' and al=='wide')      # corner takes WR1 -> WR2 gets the ball (Loeb: "they picked on the number two")
                    if not (marry or (leak and prod) or promote): continue
                    fade=''
                    if shell=='zone' and al=='wide' and pl.slot<0.30: fade='outside WR vs zone'
                    if shell=='man' and pos=='TE' and not man_guy: fade='TE vs man'
                    if pos=='RB' and shell=='man': fade='RB rec vs man'
                    if role=='WR1' and elite_cb and shell!='zone': fade='WR1 vs elite/shadow CB'
                    if fade: continue
                    score=marry+leak+prod+fit+promote
                    stats=[]
                    if al=='wide' and role in('WR1','WR2','WR3'): stats.append('receiving_yards')
                    if role=='SLOT' and al=='slot': stats.append('receiving_yards')                   # slot yards only on the slot-alignment read (v6 any-alignment version graded 6-13)
                    if shell!='man' and tpg>=6 and role in('WR1','WR2','SLOT'): stats.append('receptions')
                    if role in('TE','RB') and shell!='man' and tpg>=5: stats.append('receptions')                    # TE/RB only on catches, only vs zone/bal
                    for stat in dict.fromkeys(stats):
                        LEGS.append(dict(gidx=g,team=tm,opp=opp,player=pl.player,nk=pl.nk,pos=pos,role=role,align=al,shell=shell,stat=stat,score=score,marry=marry,prod=prod,fit=fit,qlim=int((g,pl.nk) in QLIM),
                                         tshare=round(pl.tshare,3),tpg=round(tpg,1),reason=f"{role} {shell} D, leaks {al} rk{int(Dd[f'def_{al}_rk'])}, QB->{al} rk{int(Oo[f'off_{al}_rk'])}, {pos} prod rk{int(min(Dd[f'al_{pos}_ryds_rk'],Dd[f'al_{pos}_rec_rk']))}, {tpg:.1f} tgt/g"+(', promoted (WR1 faces elite CB)' if promote else '')+(', Q-limited' if (g,pl.nk) in QLIM else '')))
            # --- quarterback: every read as a flag ---
            qb=PS[(PS.tm==tm)&(PS.pg=='QB')&(PS.gidx<g)&(PS.season==2026)]
            if len(qb):
                qb=qb.sort_values('gidx'); starter=qb.groupby('nk').attempts.sum().idxmax(); qg=qb[qb.nk==starter]
                if len(qg)>=2 and (g,starter) not in OUT:
                    pid_=RSq.get(starter)
                    ypa_b,ypa_nb=qb_blitz(pid_,g) if pid_ else (np.nan,np.nan)
                    f=dict(eff=int((shell=='man' and Oo.get('o_man_yprr_rk',99)<=TOPN) or (shell=='zone' and Oo.get('o_zone_yprr_rk',99)<=TOPN) or (shell=='bal' and min(Oo.get('o_man_yprr_rk',99),Oo.get('o_zone_yprr_rk',99))<=TOPN)),
                           leakp=int(Dd.get('al_pass_yds_rk',99)<=TOPN),
                           blitz=int(Dd.get('press_rk',99)<=TOPN and np.nan_to_num(ypa_b)>=np.nan_to_num(ypa_nb)),      # heavy-pressure D vs QB who holds up vs blitz
                           dog=int(gm.spread>=3), total=int(np.nan_to_num(gm.total_line)>=47), vol=int(qg.passing_yards.median()>=200))
                    rush_g=qg.rushing_yards.mean(); mobile=int(rush_g>=10)
                    LEGS.append(dict(gidx=g,team=tm,opp=opp,player=qg.player_display_name.iloc[-1],nk=starter,pos='QB',role='QB',qlim=0,align='qb',shell=shell,stat='passing_yards',score=sum(f.values()),marry=1,prod=f['leakp'],fit=f['eff'],tpg=np.nan,tshare=np.nan,**{'f_'+k:v for k,v in f.items()},reason=f"flags {f}"))
                    if mobile:
                        LEGS.append(dict(gidx=g,team=tm,opp=opp,player=qg.player_display_name.iloc[-1],nk=starter,pos='QB',role='QB',qlim=0,align='qb',shell=shell,stat='rushing_yards',score=0,marry=0,prod=0,fit=1,tpg=np.nan,tshare=np.nan,
                                         f_mobile=1,f_press=int(Dd.get('press_rk',99)<=TOPN),f_man=int(shell=='man'),f_qbyds8=int(Dd.get('al_QB_rush_rk',99)<=8),reason=f"mobile QB {rush_g:.0f} rush yds/g, D pressure rk{int(Dd.get('press_rk',99))}, shell {shell}"))
            # --- rushers: every read as a flag ---
            lead_share=P[(P.tm==tm)&(P.position.isin(['HB','RB']))].cshare.max()
            for _,pl in P[(P.tm==tm)&(P.position.isin(['HB','RB']))&(P.cshare>=0.40)&(P.cshare>=lead_share-1e-9)].iterrows():
                if tm not in RF.index or opp not in RF.index: continue
                is_lead=int(pl.cshare>=lead_share-1e-9)
                Ro,Rd=RF.loc[tm],RF.loc[opp]
                top_b=max(['edge','tackle','guard','middle'],key=lambda b: np.nan_to_num(Ro.get(f'o_xs_{b}',-9)))   # where this offense runs MORE than the league
                f=dict(gap=int(Rd.get(f'd_ypc_{top_b}_rk',99)<=TOPN and np.nan_to_num(Ro.get(f'o_xs_{top_b}',0))>=0.05), light=int(Rd.get('d_light_rk',99)<=12), succ=int(Dd.get('rsucc_al_rk',99)<=12),
                       tackle=int(Dd.get('d_miss_tkl_rk',99)<=10 and np.nan_to_num(pl.yco_att)>=3.0), fav=int(gm.spread<=-3), runrate=int(Oo.get('o_runrate_rk',99)<=12),
                       ypc=int(Dd.get('ypc_al_rk',99)<=10), share65=int(pl.cshare>=0.65),
                       brk=int(np.nan_to_num(pl.brk_pct)>=0.10), pypc=int(np.nan_to_num(pl.ypc_p)>=4.5), xrun=int(Dd.get('xrun_al_rk',99)<=10), lead=is_lead,
                       light8=int(Rd.get('d_light_rk',99)<=8), tkl12=int(Dd.get('d_miss_tkl_rk',99)<=12), ypc45=int(np.nan_to_num(pl.ypc_p)>=4.5))   # the three board reads (2 of 3)
                LEGS.append(dict(gidx=g,team=tm,opp=opp,player=pl.player,nk=pl.nk,pos='RB',role='RB',qlim=int((g,pl.nk) in QLIM),align='bf',shell=shell,stat='rushing_yards',score=sum(f.values()),marry=f['gap'],prod=f['succ'],fit=1,tpg=np.nan,
                                 light_rk=int(Rd.get('d_light_rk',99)),runrate_rk=int(Oo.get('o_runrate_rk',99)),light_pct=round(float(np.nan_to_num(Rd.get('d_light',np.nan))),3),succ_rk=int(Dd.get('rsucc_al_rk',99)),ypc_rk=int(Dd.get('ypc_al_rk',99)),
                                 tshare=round(pl.cshare,3),**{'f_'+k:v for k,v in f.items()},reason=f"carry {pl.cshare:.2f} yco {np.nan_to_num(pl.yco_att):.1f} ypc {np.nan_to_num(pl.ypc_p):.1f} brk {np.nan_to_num(pl.brk_pct):.0%} | {top_b} | flags {f} | spread {gm.spread:+.1f}"))
    X=pd.DataFrame(LEGS).sort_values('score',ascending=False).drop_duplicates(['gidx','nk','stat']); print('\ncandidates:',X.groupby(['gidx','stat']).size().unstack(fill_value=0).to_string())
    # ---------------- the line: main rung (nearest -110), must be >= -160 ----------------
    rows=[]
    for _,r in X.iterrows():
        l=L[(L.gidx==r.gidx)&(L.nk==r.nk)&(L.market==r.stat)]
        if l.empty: continue
        ring=l[l.price>=RING].sort_values('imp',ascending=False)          # everything -160 or better, most favored first
        if ring.empty: continue
        med,n=last4(r.nk,r.stat,r.gidx)
        if r.stat=='receptions':
            if np.isnan(med) or n<3: continue
            ring=ring[ring.point<=med-1.0]                                    # rung a full catch under his last-4 median
        elif r.stat=='rushing_yards' and r.pos=='RB':
            if np.isnan(med) or n<3: continue
            main=l.assign(d=(l.imp-0.5238).abs()).sort_values('d').head(1)          # rung 0: the main line, as the book posts it
            below=l[(l.point<main.point.iloc[0])&(l.price>=RING)].sort_values('point',ascending=False).head(1)   # rung 1: one alt below main, still >= -160 (how it is bet)
            ring=pd.concat([below if len(below) else main, main])                     # rung 0 = bet rung (one alt down), rung 1 = main line for reference
        elif r.stat=='rushing_yards':                                             # QB rush: one alt below main (>= -160), else main
            if np.isnan(med) or n<3: continue
            main=l.assign(d=(l.imp-0.5238).abs()).sort_values('d').head(1)
            below=l[(l.point<main.point.iloc[0])&(l.price>=RING)].sort_values('point',ascending=False).head(1)
            ring=pd.concat([below if len(below) else main, main])
        elif r.stat=='passing_yards':
            if np.isnan(med) or n<3: continue
            ring=ring[ring.point<=med-15]
        if r.get('qlim',0)==1 and len(ring)>1 and r.stat!='rushing_yards': ring=ring.iloc[1:]   # questionable/limited: give up the most favored rung (rush legs tested without this)
        if ring.empty: continue
        a=PS[(PS.nk==r.nk)&(PS.gidx==r.gidx)]
        actual=float(a.iloc[0][r.stat]) if len(a) else np.nan
        picks=[ring.iloc[0]]
        if r.stat=='rushing_yards':
            if len(ring)>1: picks.append(ring.iloc[1])                                  # rung 1 = main line, reference only
        elif r.score>=3 and r.marry==1 and len(ring)>1: picks.append(ring.iloc[1])      # strongest reads: floor rung + one rung up
        for k,main in enumerate(picks):
            rows.append({**r.to_dict(),'rung':k,'point':main.point,'price':main.price,'imp':round(main.imp,3),'l4_med':med,'actual':actual,'hit':(np.nan if np.isnan(actual) else int(actual>main.point)),'under_hit':(np.nan if np.isnan(actual) else int(actual<main.point))})
    R=pd.DataFrame(rows); globals()['RALL']=R.copy()
    _vc={'passing_yards':'attempts','rushing_yards':'carries','receiving_yards':'targets','receptions':'targets'}
    def _vt(r):
        h=PS[(PS.nk==r.nk)&(PS.gidx<r.gidx)&(PS.season==2026)].sort_values('gidx')[_vc[r.stat]].values
        return (h[-2:].mean()/h.mean()) if len(h) and h.mean()>0 else np.nan
    R['voltr']=R.apply(_vt,axis=1)
    R['f_line65']=((R.stat=='rushing_yards')&(R.point<=65)).astype(int)
    R['grp']=np.select([R.role.isin(['WR1','WR2','TE','SLOT'])&(R.rung==0),R.role.isin(['WR1','WR2','TE','SLOT'])&(R.rung==1),(R.pos=='QB')&(R.stat=='passing_yards'),(R.pos=='QB')&(R.stat=='rushing_yards'),(R.pos=='RB')&(R.stat=='rushing_yards')],
                       ['WR/TE','WR/TE 2nd rung','QB pass','QB rush','RB rush'],'')
    keep=(R.grp.isin(['WR/TE','WR/TE 2nd rung'])&(R.role=='_not_called_')
          |((R.grp=='QB pass')&(R.rung==0)&(R.point>=200)&((R.f_total==1)|(R.f_eff==1))&(R.price<=-140)&(R.voltr>=0.9))
          |((R.grp=='QB rush')&(R.rung<0)&((R.f_man==1)|(R.f_qbyds8==1)))
          |((R.grp=='RB rush')&(R.rung==0)&((R.f_light8.fillna(0)+R.f_tkl12.fillna(0)+R.f_ypc45.fillna(0))>=2)&(R.voltr>=0.9)))
    R['called']=keep.astype(int)
    POOL=R[((R.rung==0)&(R.grp!=''))|(R.grp=='WR/TE 2nd rung')].copy()       # every candidate leg the engine looked at, called or not
    mains=R[(R.stat=='rushing_yards')&(R.rung==1)][['gidx','nk','stat','point','price']].rename(columns={'point':'main_point','price':'main_price'})
    POOL=POOL.merge(mains,on=['gidx','nk','stat'],how='left')
    B=POOL
    def _vol_ok(r): return pd.notna(r.voltr) and r.voltr>=0.9
    def _read(r):
        if r.grp=='QB rush':
            fired=[x for x,f in (('man shell',r.f_man),('D QB-rush yds allowed worst-8',r.f_qbyds8)) if f==1]
            return 'mobile QB; '+(' + '.join(fired) if fired else 'no man shell, no QB-rush leak')+' -> shown, not called (QB rush is not called in v24)'
        if r.grp=='RB rush':
            fired=[x for x,f in (('light box top-8',r.f_light8),('missed tackles top-12',r.f_tkl12),('YPC>=4.5',r.f_ypc45)) if f==1]
            why=[]
            if len(fired)<2: why.append('needs 2 of 3 reads')
            if not _vol_ok(r): why.append('carries falling: last 2 games under 90% of his 2026 average')
            return 'lead back; '+(' + '.join(fired) if fired else 'none of the 3 reads')+('' if r.called else ' -> not called ('+'; '.join(why or ['rung'])+')')
        if r.grp=='QB pass' and not r.called:
            why=[]
            if r.point<200: why.append('rung under 200')
            if not (r.f_total==1 or r.f_eff==1): why.append('no total >= 47 or shell-efficiency read')
            if not r.price<=-140: why.append('price longer than -140')
            if not _vol_ok(r): why.append('attempts falling: last 2 games under 90% of his 2026 average')
            return str(r.reason)+' -> not called ('+'; '.join(why or ['rung'])+')'
        if r.grp in ('WR/TE','WR/TE 2nd rung') and not r.called: return str(r.reason)+' -> shown, not called (WR/TE is not called in v24)'
        return str(r.reason)
    B['read']=B.apply(_read,axis=1)
    cols=['gidx','team','opp','player','pos','role','grp','stat','point','price','main_point','main_price','l4_med','read','called','actual','hit']
    POOL=B.sort_values(['gidx','grp','team'])[cols]
    POOL.to_csv(f'{D}/live_board_pool_{WEEKS[-1]}.csv',index=False)                 # called + not called
    B=POOL[POOL.called==1].copy(); B.to_csv(f'{D}/live_board_{MODE.lower()}_{WEEKS[-1]}.csv',index=False)
    print(f'   pool: {len(POOL)} candidate legs, {len(B)} called, {len(POOL)-len(B)} looked at but not called')
    rec=lambda d: f'{int(d.hit.sum())}-{int(len(d)-d.hit.sum())} ({d.hit.mean():.0%}, {len(d)/len(WEEKS):.1f}/wk)' if len(d) and d.hit.notna().any() else f'{len(d)} legs ({len(d)/len(WEEKS):.1f}/wk)'
    print(f'\n################ {MODE} {WEEKS}')
    Bg=B[B.hit.notna()] if MODE=='TEST' else B
    if MODE=='TEST' and len(Bg)<len(B): print(f'   ({len(B)-len(Bg)} legs with no stat line that week - player did not play - left out of the record)')
    for g_ in ['WR/TE','WR/TE 2nd rung','QB pass','QB rush','RB rush']: print(f'   {g_:16s} {rec(Bg[Bg.grp==g_])}')
    print(f'   {"TOTAL":16s} {rec(Bg)} | avg price {Bg.price.mean():.0f} | per week {Bg.groupby("gidx").size().to_dict()}')
    if MODE=='BOARD':
        pd.set_option('display.width',250); print(B.drop(columns=['actual','hit']).to_string(index=False))
        html=B.drop(columns=['actual','hit']).to_html(index=False,classes='board',border=0)
        open(f'{D}/live_board_{WEEKS[-1]}.html','w').write('<html><head><meta charset="utf-8"><style>body{font-family:Arial;font-size:13px}table{border-collapse:collapse}td,th{padding:4px 8px;border-bottom:1px solid #ddd;text-align:left}th{background:#222;color:#fff}</style></head><body><h2>Board '+str(WEEKS[-1])+'</h2>'+html+'</body></html>')
        print('wrote',f'{D}/live_board_{WEEKS[-1]}.html')
    return B
print('\n>>> depth chart pass (adds only - the week 6 board below is built after this and nothing is removed)')
DCMODE=True; run(12, verbose=False); _RD=RALL.copy()
print('\n>>> week 6 board pass')
DCMODE=False; B=run(12, verbose=False)
if MODE=='BOARD':
    _W=WEEKS[-1]; _pf=f'{D}/live_board_pool_{_W}.csv'; _bf=f'{D}/live_board_board_{_W}.csv'; _PO=pd.read_csv(_pf)
    _A=_RD[(_RD.gidx<0)&(_RD.pos.isin(['WR','TE']))&(_RD.rung==0)&(_RD.role.isin(['WR1','WR2','TE']))&(_RD.stat.isin(['receiving_yards','receptions']))]
    _on=set(zip(_PO[_PO.called==1].player,_PO[_PO.called==1].stat)); _add=[]; _n=0
    for _r in _A.itertuples():
        if (_r.player,_r.stat) in _on: continue
        _n+=1; _rd=f"{_r.reason} | ADDED by depth chart: team lists him WR{int(DCR.get((_W,_r.team,_r.nk),99))}"
        _m=(_PO.player==_r.player)&(_PO.stat==_r.stat)&(_PO.grp=='WR/TE')
        if _m.any(): _PO.loc[_m,'called']=1; _PO.loc[_m,'read']=_rd
        else: _add.append(dict(gidx=_W,team=_r.team,opp=_r.opp,player=_r.player,pos=_r.pos,role=_r.role,grp='WR/TE',stat=_r.stat,point=_r.point,price=_r.price,main_point=np.nan,main_price=np.nan,l4_med=_r.l4_med,read=_rd,called=1,actual=np.nan,hit=np.nan))
        print(f'   DEPTH CHART ADD: {_r.team} {_r.player} ({_r.role} on the depth chart) {_r.stat} {_r.point} at {_r.price} | last-4 median {_r.l4_med}')
    if _add: _PO=pd.concat([_PO,pd.DataFrame(_add)],ignore_index=True)
    _PO.to_csv(_pf,index=False); _PO[_PO.called==1].to_csv(_bf,index=False)
    print(f'   depth chart added {_n} leg(s); week 6 board legs kept: all. Called now: {int((_PO.called==1).sum())}')

