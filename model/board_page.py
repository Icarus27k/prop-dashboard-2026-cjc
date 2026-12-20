# WEEK 6 BOARD HTML v1 - the week-5 style board (dark, tabs, chips, stat cards, stars, parlay, ESPN grading, refresh lines, XLS) fed by the
# Loeb engine legs (live_board_board_<week>.csv). New this week:
#   - ALT LINE SELECTOR: every row expands to the full DK ladder for that player/market; tap a rung and the parlay carries that rung/price.
#   - MATCHUP RANKS rebuilt from PFF flat tables (no API): WR receiving grade + rank vs the opponent's top-3 CBs by coverage snaps, each with
#     coverage grade + rank. Advantage 1-5 = WR percentile up, CB percentile down (best WR vs worst CB = 5). Numbers shown so direction is checkable.
#   - Recent form tab (L3 avg above the DK main line) for every player with a line.
# Reads My Drive/PFF: live_board_board_<WEEK>.csv, lines/alt_lines_wk<w>_live.parquet, flat/facet_receiving_summary.parquet,
#   flat/facet_defense_coverage.parquet, odds_key.txt; nflverse stats/injuries/schedules via nflreadpy.
# Writes: index.html, week<w>_board.html, week<w>_site.zip
import os, re, json, zipfile, unicodedata, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from google.colab import drive; drive.mount('/content/drive'); D='/content/drive/MyDrive/PFF'
WEEK=202610; W=WEEK%100; SEASON=WEEK//100
HR={'WR/TE':0.82,'WR/TE 2nd rung':0.85,'QB pass':0.71,'QB rush':0.74,'RB rush':0.76}      # weeks 3-5 backtest hit rate by group (live_board TEST)
def norm(n):
    n=unicodedata.normalize('NFKD',str(n)).encode('ascii','ignore').decode().lower(); n=re.sub(r'\b(jr|sr|ii|iii|iv|v)\b','',n); return re.sub(r'[^a-z]','',n)
def say(*a): print(' '.join(str(x) for x in a),flush=True)
PFF2NV={'ARZ':'ARI','BLT':'BAL','CLV':'CLE','HST':'HOU','LAR':'LA','SL':'LA','SD':'LAC','OAK':'LV','JAC':'JAX'}
nv=lambda t: PFF2NV.get(t,t)
# ---------------- legs ----------------
OUT=f'{D}/week{W}_board'; os.makedirs(OUT,exist_ok=True)
pool=f'{D}/live_board_pool_{WEEK}.csv'
B=pd.read_csv(pool if os.path.exists(pool) else f'{D}/live_board_board_{WEEK}.csv'); B=B[B.gidx==WEEK].copy()
if 'called' not in B: B['called']=1
B['nk']=B.player.map(norm); B['hr']=np.where(B.called==1,B.grp.map(HR).fillna(0.75),np.nan)
say('pool:',len(B),'| called:',int(B.called.sum()),'| not called:',int((B.called==0).sum()), B[B.called==1].grp.value_counts().to_dict())
# ---------------- lines / ladders ----------------
MK={'player_reception_yds_alternate':'receiving_yards','player_receptions_alternate':'receptions','player_rush_yds_alternate':'rushing_yards','player_pass_yds_alternate':'passing_yards'}
L=pd.read_parquet(f'{D}/lines/alt_lines_wk{W}_live.parquet'); L=L[L.side=='Over'].copy(); L['market']=L.market.map(MK); L=L.dropna(subset=['market'])
L['nk']=L.player.map(norm); L=L.drop_duplicates(['nk','market','point']).sort_values('point')
p=L.price.astype(float); L['imp']=np.where(p<0,-p/(-p+100),100/(p+100))
LAD={}
for (nk,mk),g in L.groupby(['nk','market']): LAD[f'{nk}|{mk}']=[[float(a),int(b)] for a,b in zip(g.point,g.price)]
MAIN={k:min(v,key=lambda x: abs((-x[1]/(-x[1]+100) if x[1]<0 else 100/(x[1]+100))-0.5238))[0] for k,v in LAD.items()}
PLAYERNAME={nk:n for nk,n in zip(L.nk,L.player)}
# ---------------- nflverse: form, season, def allowed, injuries, schedule ----------------
import sys, subprocess
try: import nflreadpy as nfl
except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','nflreadpy']); import nflreadpy as nfl
PS=nfl.load_player_stats([SEASON-1,SEASON]).to_pandas(); PS['gidx']=PS.season*100+PS.week
if 'season_type' in PS: PS=PS[PS.season_type=='REG']
PS=PS.rename(columns={('team' if 'team' in PS else 'recent_team'):'tm'})
for c in ['receptions','receiving_yards','rushing_yards','passing_yards']: PS[c]=pd.to_numeric(PS[c],errors='coerce').fillna(0)
PS['nk']=PS.player_display_name.map(norm); PS['pg']=PS.position.replace({'FB':'RB','HB':'RB'}); PS=PS[PS.gidx<WEEK].sort_values('gidx')
SCH=nfl.load_schedules([SEASON]).to_pandas(); gw=SCH[SCH.week==W]
OPP={}
for r in gw.itertuples(): OPP[r.home_team]=r.away_team; OPP[r.away_team]=r.home_team
KO={r.home_team:str(r.gameday)+' '+str(r.gametime) for r in gw.itertuples()}; KO.update({r.away_team:str(r.gameday)+' '+str(r.gametime) for r in gw.itertuples()})
_S=SCH.copy(); _S['gidx']=_S.season*100+_S.week
_O={(r.gidx,r.home_team):r.away_team for r in _S.itertuples()}; _O.update({(r.gidx,r.away_team):r.home_team for r in _S.itertuples()})
PS['opp']=[_O.get((g,t)) for g,t in zip(PS.gidx,PS.tm)]
cur=PS[PS.season==SEASON]
def form(nk,stat,point):
    h=PS[PS.nk==nk][stat].values; c=cur[cur.nk==nk][stat].values
    l3=float(np.mean(h[-3:])) if len(h)>=1 else None; l6=float(np.mean(h[-6:])) if len(h)>=1 else None
    sav=float(np.mean(c)) if len(c) else None; gp=int(len(c)); l5=int((h[-5:]>point).sum()) if len(h) else None
    return l3,l6,sav,gp,l5,' / '.join(str(int(x)) for x in h[-3:])
def allowed(opp,pos,stat):
    x=cur[(cur.opp==opp)&(cur.pg==pos)]
    if x.empty: return None
    return float(x.groupby('gidx')[stat].sum().mean())
INJ=nfl.load_injuries([SEASON]).to_pandas(); INJ=INJ[INJ.week==W]; INJ['nk']=INJ[('full_name' if 'full_name' in INJ else 'player_name')].map(norm)
INJM={r.nk:(str(r.report_status)+(' ('+str(r.report_primary_injury)+')' if 'report_primary_injury' in INJ and pd.notna(r.report_primary_injury) else '')) for r in INJ.itertuples() if pd.notna(r.report_status)}
rows=[]
for r in B.itertuples():
    l3,l6,sav,gp,l5,last3=form(r.nk,r.stat,r.point)
    rows.append(dict(player=r.player,nk=r.nk,tm=r.team,opp=r.opp,pos=r.pos,grp=r.grp,mkt=r.stat,pt=float(r.point),price=int(r.price),
        main=(None if pd.isna(r.main_point) else float(r.main_point)),mainp=(None if pd.isna(r.main_price) else int(r.main_price)),
        hr=(None if pd.isna(r.hr) else float(r.hr)),bd=int(r.called),l4=(None if pd.isna(r.l4_med) else float(r.l4_med)),l3=l3,l6=l6,savg=sav,gp=gp,l5=l5,last3=last3,
        oal=allowed(r.opp,r.pos,r.stat),inj=INJM.get(r.nk,''),read=str(r.read),ko=KO.get(r.team,''),lad=LAD.get(f'{r.nk}|{r.stat}',[[float(r.point),int(r.price)]])))
# ---------------- Recent form tab: every player with a DK line, L3 avg above the main line ----------------
FORM=[]
for k,mainpt in MAIN.items():
    nk,mk=k.split('|'); h=PS[PS.nk==nk][mk].values
    if len(h)<3: continue
    l3=float(np.mean(h[-3:]))
    if l3>mainpt:
        tm=PS[PS.nk==nk].tm.iloc[-1]
        FORM.append([PLAYERNAME.get(nk,nk),tm,OPP.get(tm,''),mk.replace('_',' '),mainpt,round(l3,1),round(l3-mainpt,1),' / '.join(str(int(x)) for x in h[-3:])])
FORM.sort(key=lambda x:-x[6])
# ---------------- Matchup ranks: PFF flat tables, per-CB ----------------
def F(name):
    df=pd.read_parquet(f'{D}/flat/{name}.parquet'); df=df[(df.season==SEASON)]; df['gidx']=df.season*100+df.week; return df[df.gidx<WEEK]
def pick(df,pats):
    for p_ in pats:
        c=[x for x in df.columns if re.search(p_,x)]
        if c: return c[0]
    return None
RS=F('facet_receiving_summary'); DC=F('facet_defense_coverage')
RS['tm']=RS.team.map(nv); DC['tm']=DC.team.map(nv)
wg=pick(RS,[r'^grades_pass_route$',r'^grades_offense$',r'grades.*receiv',r'grades.*route',r'^grades_']); wr_routes=pick(RS,[r'^routes$'])
cg=pick(DC,[r'^grades_coverage_defense$',r'grades.*coverage',r'^grades_defense$']); csn=pick(DC,[r'^snap_counts_coverage$',r'coverage.*snap',r'snap_counts_pass_play',r'^snap_counts'])
say('matchup cols -> WR grade:',wg,'| routes:',wr_routes,'| CB grade:',cg,'| CB snaps:',csn)
MATCH=[]
if wg and cg and csn:
    r_=RS[RS.position.isin(['WR','TE'])].copy(); r_['w']=r_[wr_routes].fillna(0) if wr_routes else 1.0
    wr=r_.groupby('player_id').apply(lambda x: pd.Series({'player':x.player.iloc[-1],'tm':x.tm.iloc[-1],'pos':x.position.iloc[-1],'routes':x.w.sum(),'grade':np.average(x[wg].fillna(0),weights=np.maximum(x.w,1))})).reset_index()
    wr=wr[wr.routes>=60]; wr['rk']=wr.grade.rank(ascending=False,method='min'); nWR=len(wr)
    d_=DC[DC.position.isin(['CB','DB'])].copy()
    cb=d_.groupby('player_id').apply(lambda x: pd.Series({'player':x.player.iloc[-1],'tm':x.tm.iloc[-1],'snaps':x[csn].fillna(0).sum(),'grade':np.average(x[cg].fillna(0),weights=np.maximum(x[csn].fillna(0),1))})).reset_index()
    cb=cb[cb.snaps>=80]; cb['rk']=cb.grade.rank(ascending=False,method='min'); nCB=len(cb)
    wr['nk']=wr.player.map(norm); onboard=set(B[(B.pos.isin(['WR','TE']))&(B.called==1)].nk); withline=set(k.split('|')[0] for k in LAD if k.endswith('receiving_yards'))
    for w_ in wr[wr.nk.isin(onboard|withline)].itertuples():
        op=OPP.get(w_.tm)
        if not op: continue
        for c_ in cb[cb.tm==op].sort_values('snaps',ascending=False).head(3).itertuples():
            adv=int(np.clip(round(1+4*(0.5*(1-w_.rk/nWR)+0.5*(c_.rk/nCB))),1,5))
            MATCH.append([w_.player,w_.tm,op,w_.pos,round(float(w_.grade),1),f'{int(w_.rk)}/{nWR}',c_.player,int(c_.snaps),round(float(c_.grade),1),f'{int(c_.rk)}/{nCB}',adv,int(w_.nk in onboard),
                          f'{w_.player} recv grade {w_.grade:.1f} (rank {int(w_.rk)} of {nWR}, higher = better WR) vs {c_.player} coverage grade {c_.grade:.1f} (rank {int(c_.rk)} of {nCB}, rank 1 = best CB); {int(c_.snaps)} coverage snaps'])
    MATCH.sort(key=lambda x:(-x[11],-x[10]))
    say(f'matchup: {nWR} WR/TE graded, {nCB} CBs graded, {len(MATCH)} rows')
else: say('matchup: columns not found, tab empty')
KEY=''
for p_ in (f'{D}/odds_key.txt','/content/drive/MyDrive/nfl/odds_key.txt'):
    if os.path.exists(p_): KEY=open(p_).read().strip(); break
MB={}
for m in MATCH:
    nk=norm(m[0]); k=f'{nk}|receiving_yards'
    if k not in LAD: m.append(None); continue
    if nk not in MB:
        ex=[i for i,x in enumerate(rows) if x['nk']==nk and x['mkt']=='receiving_yards' and x.get('bd',1)==1]
        if ex: MB[nk]=ex[0]
        else:
            pt=MAIN[k]; pr=[x[1] for x in LAD[k] if x[0]==pt][0]; l3,l6,sav,gp,l5,last3=form(nk,'receiving_yards',pt)
            rows.append(dict(player=m[0],nk=nk,tm=m[1],opp=m[2],pos=m[3],grp='Matchup',mkt='receiving_yards',pt=float(pt),price=int(pr),main=float(pt),mainp=int(pr),hr=None,bd=0,l4=None,l3=l3,l6=l6,savg=sav,gp=gp,l5=l5,last3=last3,oal=allowed(m[2],m[3],'receiving_yards'),inj=INJM.get(nk,''),read=m[12],ko=KO.get(m[1],''),lad=LAD[k])); MB[nk]=len(rows)-1
    m.append(MB[nk])
say('matchup rows with a DK ladder:',sum(1 for m in MATCH if m[-1] is not None),'| extra matchup legs added to the pool:',sum(1 for r in rows if r['grp']=='Matchup'))
DATA={'board':rows,'form':{'cols':['player','team','opp','market','dk main','L3 avg','gap','last 3'],'rows':FORM},
      'match':{'cols':['WR','team','opp','pos','WR grade','WR rank','CB','CB cov snaps','CB cov grade','CB rank','advantage','on board','reasoning','bid'],'rows':MATCH}}
META=f"Week {W} &middot; built {pd.Timestamp.utcnow().strftime('%Y%m%d_%H%MZ')} &middot; {int(B.called.sum())} bets of {len(rows)} legs looked at &middot; overs &middot; ring -160 or better &middot; HR = weeks 3-5 backtest hit rate of the leg's rule group"
HTML=r'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Week __W__ Prop Board</title><style>
:root{--bg:#0d0d0f;--pn:#17181c;--bd:#2a2c33;--tx:#e9eaee;--mu:#8b8f99;--ac:#3b82f6;--gn:#22c55e;--rd:#ef4444;--yl:#eab308}
*{box-sizing:border-box}body{margin:0;padding:10px;background:var(--bg);color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:14px}
h1{font-size:17px;margin:0 0 2px}.sub{color:var(--mu);font-size:11px;margin-bottom:8px}
.bar{position:sticky;top:0;background:var(--bg);z-index:10;padding:6px 0;border-bottom:1px solid var(--bd)}
.tabs{display:flex;gap:6px;margin-bottom:7px;flex-wrap:wrap}.tab{padding:7px 12px;background:var(--pn);border:1px solid var(--bd);border-radius:7px;cursor:pointer;font-size:12.5px}.tab.on{background:var(--ac);border-color:var(--ac);color:#fff}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:7px}.chip{padding:5px 10px;background:var(--pn);border:1px solid var(--bd);border-radius:14px;cursor:pointer;font-size:12px;color:var(--mu)}.chip.on{background:#1e3a5f;border-color:var(--ac);color:var(--tx)}
.btns{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px}.btn{padding:6px 11px;background:var(--pn);border:1px solid var(--bd);border-radius:6px;color:var(--tx);font-size:12px;cursor:pointer}.btn.on{border-color:var(--ac);background:#1e3a5f}
select.btn{appearance:auto}.tally{font-size:12px;color:var(--mu);margin-bottom:4px}.tally b{color:var(--tx)}
.wrap{overflow-x:auto;-webkit-overflow-scrolling:touch}table{border-collapse:collapse;width:100%;font-size:12.5px;margin-top:6px}
th,td{padding:6px 7px;border-bottom:1px solid var(--bd);text-align:left;white-space:nowrap}th{background:var(--pn);color:var(--mu);font-weight:600;font-size:11px;text-transform:uppercase;cursor:pointer;position:sticky;top:0}
tr:nth-child(even) td{background:#121317}tr.off td{opacity:.55}tr.out td{opacity:.45;text-decoration:line-through}tr.started td{opacity:.75}
.pl{font-weight:600;cursor:pointer}.p{font-weight:700}.hi{color:var(--gn)}.lo{color:var(--rd)}.md{color:var(--yl)}.st{font-weight:700;font-size:11px}
.star{cursor:pointer;color:#444;font-size:15px}.star.on{color:#fbbf24}.add{cursor:pointer;color:#555;font-size:16px;font-weight:700;padding:0 4px}.add.on{color:var(--gn)}
.cardrow td{background:#0a0a0c!important;padding:0}.card{display:flex;flex-wrap:wrap;gap:8px;padding:9px 10px}
.box{background:var(--pn);border:1px solid var(--bd);border-radius:7px;padding:7px 10px;min-width:96px}.box .k{color:var(--mu);font-size:10px;text-transform:uppercase}.box .v{font-size:15px;font-weight:700;margin-top:2px}
.read{flex-basis:100%;color:var(--mu);font-size:12px;white-space:normal}.lad{flex-basis:100%;display:flex;flex-wrap:wrap;gap:5px;align-items:center}.lad .k{color:var(--mu);font-size:11px;margin-right:4px}
.rung{padding:4px 8px;border:1px solid var(--bd);border-radius:6px;background:var(--pn);cursor:pointer;font-size:12px}.rung.sel{border-color:var(--ac);background:#1e3a5f}.rung.model{outline:1px dashed var(--yl)}.rung.dim{opacity:.45}
.adv{display:inline-block;height:9px;background:var(--gn);border-radius:2px;vertical-align:middle}.rs{white-space:normal;min-width:260px;color:var(--mu);font-size:11.5px}
.srch{width:100%;padding:7px 9px;background:var(--pn);border:1px solid var(--bd);border-radius:6px;color:var(--tx);font-size:13px;margin-bottom:6px}
.note{color:var(--mu);font-size:11px;margin-top:10px;line-height:1.5}
#pp{background:var(--pn);border:1px solid var(--bd);border-radius:8px;padding:8px 10px;margin:6px 0;font-size:12.5px}#pp .lg{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--bd)}
#pp input{background:var(--bg);border:1px solid var(--bd);color:var(--tx);border-radius:5px;padding:5px 7px;font-size:12.5px;width:90px}#pp .sv{display:flex;justify-content:space-between;align-items:center;padding:4px 0;color:var(--mu);gap:6px;flex-wrap:wrap}#pp .sv b{color:var(--tx)}
.row::-webkit-scrollbar{display:none}
@media(max-width:700px){body{padding:8px}.bar{position:static;padding:4px 0}h1{font-size:18px}.sub{display:none}.tabs,.btns,.chips{flex-wrap:nowrap;overflow-x:auto;-webkit-overflow-scrolling:touch;padding-bottom:3px;margin-bottom:4px;scrollbar-width:none}.tabs::-webkit-scrollbar,.btns::-webkit-scrollbar,.chips::-webkit-scrollbar{display:none}.tab,.btn,.chip{flex:0 0 auto;white-space:nowrap}th,td{padding:9px 6px;font-size:13.5px}.sub2{display:block;color:var(--mu);font-size:11px;font-weight:400;margin-top:1px}.card{gap:6px;padding:8px 6px}.box{min-width:0;flex:1 1 30%;padding:6px 8px}.box .v{font-size:14px}.lad{flex-wrap:nowrap;overflow-x:auto;padding-bottom:4px;scrollbar-width:none}.lad::-webkit-scrollbar{display:none}.lad .k,.rung{flex:0 0 auto}.tally{font-size:11.5px;line-height:1.5}.note{font-size:10.5px}}
</style></head><body>
<h1>Week __W__ Prop Board</h1><div class=sub>__META__</div>
<div class=bar>
 <div class=tabs id=tabs></div>
 <div class=btns><span class=btn id=ppb onclick="ppT()">Parlay (0)</span><span class=btn onclick="grade()">Refresh results</span><span class=btn onclick="refreshLines()" id=rlb>Refresh lines</span><span class=btn onclick="toXLS()">Export XLS</span></div>
 <div id=pp style="display:none"></div>
 <div id=ctl_board>
  <div class=chips id=chips></div>
  <div class=btns><span id=posb style="display:contents"></span><select class=btn id=gsel onchange="draw()"><option value="">All games</option></select>
   <span class=btn onclick="setF('all')" id=f_all>All looked at</span><span class="btn on" onclick="setF('bets')" id=f_bets>Bets (called)</span><span class=btn onclick="setF('star')" id=f_star>&#9733; My bets</span><span class=btn onclick="setF('settled')" id=f_settled>Settled</span><span class=btn onclick="setF('live')" id=f_live>Hide started</span></div>
  <div class=tally id=tally></div><div class=tally id=ijn></div>
 </div>
 <div id=ctl_info style="display:none"><input class=srch id=srch placeholder="Search player or team"><div class=tally id=icnt></div></div>
</div>
<div class=wrap><table><thead><tr id=hd></tr></thead><tbody id=tb></tbody></table></div>
<div class=note id=note></div>
<script>
var D=__DATA__,KEY="__KEY__",WK=__W__,SEASON=__S__;
var TABS=[['board','Board'],['form','Recent form'],['match','Matchup ranks']];
var tab='board',filt='bets',pos='ALL',grpOff={},sortK='grp',sortD=1,stars={},open_={},isort={},q='',sel={},par=[],saved={},stake=20,ppOpen=false,INJ={},NEWL={};
var MKAPI={receiving_yards:'player_reception_yds_alternate',rushing_yards:'player_rush_yds_alternate',passing_yards:'player_pass_yds_alternate',receptions:'player_receptions_alternate'};
var ESPN={LA:'LAR',WAS:'WSH'};
function ls(k,d){try{var v=localStorage.getItem('wk'+WK+'_'+k);return v?JSON.parse(v):d}catch(e){return d}}function lsw(k,v){try{localStorage.setItem('wk'+WK+'_'+k,JSON.stringify(v))}catch(e){}}
stars=ls('stars',{});sel=ls('sel',{});par=ls('par',[]);saved=ls('tickets',{});
D.board.forEach(function(r,i){r.id=i;r.mpt=r.pt;r.mprice=r.price;r.state='pre';r.res=null;r.chk=null;var s=sel[i];if(s&&r.lad.some(function(x){return x[0]==s})){r.pt=s;r.price=rungPrice(r,s)}});
function rungPrice(r,pt){for(var i=0;i<r.lad.length;i++)if(r.lad[i][0]==pt)return r.lad[i][1];return r.price}
function norm(s){return (s||'').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g,'').replace(/\b(jr|sr|ii|iii|iv|v)\b/g,'').replace(/[^a-z]/g,'')}
function n1(v){return v==null?'':(Math.abs(v)>=100?(+v).toFixed(0):(+v).toFixed(1)).replace(/\.0$/,'')}
function fp(p){return p>0?'+'+p:''+p}function pdec(p){return p<0?1+100/-p:1+p/100}function amer(d){return d>=2?'+'+Math.round((d-1)*100):''+Math.round(-100/(d-1))}
var COLS=[['','star'],['','add'],['#','i'],['Player','player'],['Pos','pos'],['Tm','tm'],['Opp','opp'],['Group','grp'],['Mkt','mkt'],['Line','pt'],['Price','price'],['Main','main'],['HR','hr'],['L4 med','l4'],['L3','l3'],['L6','l6'],['2026','savg'],['L5','l5'],['DefAllow','oal'],['Inj','inj'],['Check','chk'],['Result','res']];
var MOBK=['star','add','player','pt','price','hr','res'];function mob(){return window.innerWidth<700}function cols(){return mob()?COLS.filter(function(c){return MOBK.indexOf(c[1])>=0}):COLS}window.addEventListener('resize',function(){draw()});
function setTab(t){tab=t;document.getElementById('ctl_board').style.display=t=='board'?'':'none';document.getElementById('ctl_info').style.display=t=='board'?'none':'';draw()}
function setF(f){filt=f;['all','bets','star','settled','live'].forEach(function(x){document.getElementById('f_'+x).className='btn'+(x==f?' on':'')});draw()}
function setPos(p){pos=p;draw()}function tg(g){grpOff[g]=!grpOff[g];draw()}
function rows(){var g=document.getElementById('gsel').value;var d=D.board.filter(function(r){return !grpOff[r.grp]&&(pos=='ALL'||r.pos==pos)&&(!g||[r.tm,r.opp].sort().join('@')==g)});
 if(filt=='bets')d=d.filter(function(r){return r.bd});if(filt=='star')d=d.filter(function(r){return stars[r.id]});if(filt=='settled')d=d.filter(function(r){return r.res&&(r.res.s=='HIT'||r.res.s=='MISS')});if(filt=='live')d=d.filter(function(r){return r.state=='pre'});
 d.sort(function(a,b){var x=a[sortK],y=b[sortK];if(x==null)x=-1e9;if(y==null)y=-1e9;if(typeof x=='string'||typeof y=='string')return sortD*String(x).localeCompare(String(y));return sortD*(x-y)});return d}
function fmt(r,k){
 if(k=='player'&&mob())return r.player+'<span class=sub2>'+r.pos+' &middot; '+r.tm+' vs '+r.opp+' &middot; '+r.grp+(r.inj?' &middot; <span class="st '+(r.out?'lo':'md')+'">'+r.inj+'</span>':'')+'</span>';
 if(k=='star')return '<span class="star'+(stars[r.id]?' on':'')+'" onclick="event.stopPropagation();tog('+r.id+')">&#9733;</span>';
 if(k=='add')return '<span class="add'+(par.indexOf(r.id)>=0?' on':'')+'" onclick="event.stopPropagation();padd('+r.id+')">'+(par.indexOf(r.id)>=0?'&#10003;':'+')+'</span>';
 if(k=='pt')return '<b>o'+r.pt+'</b>'+(r.pt!=r.mpt?' <span class="st md">alt</span>':'');if(k=='price')return fp(r.price);if(k=='main')return r.main==null?'':'o'+r.main+(r.mainp!=null?' '+fp(r.mainp):'');
 if(k=='hr')return r.hr==null?'<span style=color:var(--mu)>not called</span>':'<span class="p '+(r.hr>=.8?'hi':r.hr>=.7?'md':'')+'">'+Math.round(r.hr*100)+'%</span>';
 if(k=='mkt')return r.mkt.replace(/_/g,' ').replace(' yards','');if(k=='l5')return r.l5==null?'':r.l5+'/5';
 if(k=='inj'&&r.inj)return '<span class="st '+(r.out?'lo':'md')+'">'+r.inj+'</span>';
 if(k=='chk'){if(!r.chk)return '';return '<span class="st '+(r.chk.s=='OK'?'hi':r.chk.s=='OUT'?'lo':'md')+'">'+r.chk.t+'</span>'}
 if(k=='res'){if(!r.res)return '<span style=color:var(--mu)>'+(r.ko||'&mdash;')+'</span>';var c=r.res.s=='HIT'?'hi':r.res.s=='MISS'?'lo':r.res.s=='LIVE'?'md':'';var tv=(r.res.s=='HIT'||r.res.s=='MISS'||r.res.s=='VOID')?' onclick="tvoid('+r.id+',event)" title="tap if he left injured = VOID" style="cursor:pointer;text-decoration:underline dotted"':'';return '<span class="st '+c+'"'+tv+'>'+r.res.t+'</span>'}
 var v=r[k];return typeof v=='string'?v:n1(v)}
function prd(s){s=String(s);if(s.indexOf('flags {')!=0)return s;var a=s.indexOf('{'),b=s.indexOf('}'),tail=s.slice(b+1);var N={eff:'offense efficient vs this coverage',total:'game total 47+',leakp:'D gives up pass yds',blitz:'pressure D, QB beats the blitz',dog:'underdog',vol:'200+ yd passer'};var on=[];s.slice(a+1,b).split(',').forEach(function(p){var kv=p.split(':'),k=kv[0].split("'").join('').trim(),v=(kv[1]||'').trim();if(v=='1')on.push(N[k]||k)});return (on.length?on.join(' + '):'no flags')+tail}
function card(r){var b=[['Model rung','o'+r.mpt+' '+fp(r.mprice)],['Main line',r.main==null?'&mdash;':'o'+r.main],['L4 median',n1(r.l4)],['Last 3',r.last3||n1(r.l3)],['Last 6 avg',n1(r.l6)],['2026 avg',n1(r.savg)],['Over line L5',r.l5==null?'&mdash;':r.l5+'/5'],['Def allows /g',n1(r.oal)],['Games',n1(r.gp)]];
 var _mi=-1;r.lad.forEach(function(x,i){if(x[0]==r.mpt)_mi=i});var LW=_mi<0?r.lad:r.lad.slice(Math.max(0,_mi-3),_mi+2);var lad='<div class=lad>'+LW.map(function(x){var pt=x[0],pr=NEWL[r.nk+'|'+r.mkt]&&NEWL[r.nk+'|'+r.mkt][pt]!=null?NEWL[r.nk+'|'+r.mkt][pt]:x[1];
  return '<span class="rung'+(pt==r.pt?' sel':'')+(pt==r.mpt?' model':'')+(pr<-160?' dim':'')+'" onclick="event.stopPropagation();pick('+r.id+','+pt+')">o'+pt+' '+fp(pr)+'</span>'}).join('')+(r.pt!=r.mpt?' <span class=rung onclick="event.stopPropagation();pick('+r.id+','+r.mpt+')">reset</span>':'')+'</div>';
 return '<div class=card>'+b.map(function(x){return '<div class=box><div class=k>'+x[0]+'</div><div class=v>'+(x[1]===''?'&mdash;':x[1])+'</div></div>'}).join('')+'<div class=read><b>Read:</b> '+prd(r.read)+'</div>'+lad+'</div>'}
function pick(id,pt){var r=D.board[id];r.pt=pt;var np=NEWL[r.nk+'|'+r.mkt]&&NEWL[r.nk+'|'+r.mkt][pt]!=null?NEWL[r.nk+'|'+r.mkt][pt]:rungPrice(r,pt);r.price=np;if(pt==r.mpt)delete sel[id];else sel[id]=pt;lsw('sel',sel);r.res=null;draw();grade()}
function drawBoard(){
 document.getElementById('hd').innerHTML=cols().map(function(c){return '<th onclick="srt(\''+c[1]+'\')">'+c[0]+(sortK==c[1]?(sortD<0?' ▾':' ▴'):'')+'</th>'}).join('');
 var d=rows(),h='';d.forEach(function(r,i){h+='<tr class="'+(r.out?'out':r.state!='pre'?'started':r.bd?'':'off')+'" onclick="exp('+r.id+')">'+cols().map(function(c){var v=c[1]=='i'?(i+1):fmt(r,c[1]);return '<td'+(c[1]=='player'?' class=pl':'')+'>'+v+'</td>'}).join('')+'</tr>';if(open_[r.id])h+='<tr class=cardrow><td colspan='+cols().length+'>'+card(r)+'</td></tr>'});
 document.getElementById('tb').innerHTML=h;
 var all=D.board.filter(function(r){return r.bd}),st=D.board.filter(function(r){return stars[r.id]});function rec(ls){var hh=ls.filter(function(r){return r.res&&r.res.s=='HIT'}).length,mm=ls.filter(function(r){return r.res&&r.res.s=='MISS'}).length,lv=ls.filter(function(r){return r.res&&r.res.s=='LIVE'}).length;return '<b class=hi>'+hh+'</b>-<b class=lo>'+mm+'</b>'+((hh+mm)?' <b>'+Math.round(100*hh/(hh+mm))+'%</b>':'')+(lv?' &middot; '+lv+' live':'')}
 var gs={};all.forEach(function(r){gs[r.grp]=gs[r.grp]||[];gs[r.grp].push(r)});
 document.getElementById('tally').innerHTML=d.length+' shown &middot; bets '+rec(all)+' &middot; &#9733; '+st.length+' bets '+rec(st)+' &middot; '+Object.keys(gs).map(function(g){return g+' '+rec(gs[g])}).join(' &middot; ');
 var gall={};D.board.forEach(function(r){gall[r.grp]=(gall[r.grp]||0)+1});document.getElementById('chips').innerHTML=Object.keys(gall).map(function(g){return '<span class="chip'+(grpOff[g]?'':' on')+'" onclick="tg(\''+g+'\')">'+g+'</span>'}).join('');
 document.getElementById('posb').innerHTML=['ALL','QB','WR','TE','RB'].map(function(p){return '<span class="btn'+(pos==p?' on':'')+'" onclick="setPos(\''+p+'\')">'+(p=='ALL'?'All':p)+'</span>'}).join('');
 var gsel=document.getElementById('gsel');if(gsel.options.length==1){var gm={};D.board.forEach(function(r){gm[[r.tm,r.opp].sort().join('@')]=1});Object.keys(gm).sort().forEach(function(g){var o=document.createElement('option');o.value=g;o.textContent=g;gsel.appendChild(o)})}
 drawPar()}
function drawInfo(){var T=D[tab];if(!T||!T.rows.length){document.getElementById('hd').innerHTML='';document.getElementById('tb').innerHTML='<tr><td>No rows for this tab this week.</td></tr>';document.getElementById('icnt').textContent='';return}
 var cols=T.cols,rs=T.rows.slice(),qq=norm(q);if(qq)rs=rs.filter(function(r){return r.some(function(v){return norm(String(v)).indexOf(qq)>=0})});
 var s=isort[tab];if(s)rs.sort(function(a,b){var x=a[s.i],y=b[s.i];if(typeof x=='number'&&typeof y=='number')return s.d*(x-y);return s.d*String(x).localeCompare(String(y))});
 document.getElementById('hd').innerHTML='<th>#</th>'+cols.map(function(c,i){if(c=='bid')return '<th>&#9733;</th><th>+</th>';return '<th onclick="isrt('+i+')">'+c+(s&&s.i==i?(s.d<0?' ▾':' ▴'):'')+'</th>'}).join('');
 document.getElementById('tb').innerHTML=rs.map(function(r,i){return '<tr>'+'<td>'+(i+1)+'</td>'+r.map(function(v,j){var c=cols[j];if(c=='bid')return v==null?'<td></td><td></td>':'<td>'+fmt(D.board[v],'star')+'</td><td>'+fmt(D.board[v],'add')+'</td>';if(c=='advantage')return '<td><span class=adv style="width:'+(v*16)+'px"></span> '+v+'/5</td>';if(c=='gap')return '<td class="'+(v>0?'hi':'lo')+'">'+v+'</td>';if(c=='on board')return '<td>'+(v?'&#9733;':'')+'</td>';if(c=='reasoning')return '<td class=rs>'+v+'</td>';return '<td>'+(v==null?'':v)+'</td>'}).join('')+'</tr>'}).join('');
 document.getElementById('icnt').textContent=(tab=='match'?'\u2605 / + bets the WR receiving yards at the DK main line (open the leg under All looked at on the Board for an alt rung). ':'')+rs.length+' rows · informational, not graded'}
function draw(){applyVoid();document.getElementById('tabs').innerHTML=TABS.map(function(t){return '<div class="tab'+(tab==t[0]?' on':'')+'" onclick="setTab(\''+t[0]+'\')">'+t[1]+'</div>'}).join('');if(tab=='board')drawBoard();else drawInfo()}
function isrt(i){var s=isort[tab];isort[tab]=(s&&s.i==i)?{i:i,d:-s.d}:{i:i,d:-1};draw()}
function exp(id){open_[id]=!open_[id];draw()}function tog(id){stars[id]=!stars[id];lsw('stars',stars);draw()}function srt(k){if(k=='star'||k=='i'||k=='add')return;if(sortK==k)sortD=-sortD;else{sortK=k;sortD=-1}draw()}
document.getElementById('srch').oninput=function(){q=this.value;draw()};
/* ---- parlay ---- */
function padd(id){var i=par.indexOf(id);if(i>=0)par.splice(i,1);else par.push(id);lsw('par',par);draw()}function ppT(){ppOpen=!ppOpen;drawPar()}
function drawPar(){var b=document.getElementById('ppb');b.textContent='Parlay ('+par.length+')';b.className='btn'+(ppOpen?' on':'');var el=document.getElementById('pp');el.style.display=ppOpen?'':'none';if(!ppOpen)return;
 var legs=par.map(function(i){return D.board[i]}),dec=1;legs.forEach(function(r){dec*=pdec(r.price)});var gm={};legs.forEach(function(r){var g=[r.tm,r.opp].sort().join('-');gm[g]=(gm[g]||0)+1});var multi=Object.keys(gm).filter(function(g){return gm[g]>2});
 var h='';if(!legs.length)h+='<div class=sv>No legs yet. Tap + on any row. Open a row to pick an alt rung first.</div>';
 legs.forEach(function(r){h+='<div class=lg><span>'+r.player+' <span style=color:var(--mu)>'+r.mkt.replace(/_/g,' ').replace(' yards','')+' o'+r.pt+(r.pt!=r.mpt?' (alt)':'')+'</span></span><span>'+fp(r.price)+' '+(r.res?'<span class="st '+(r.res.s=='HIT'?'hi':r.res.s=='MISS'?'lo':'md')+'">'+r.res.s+'</span>':'')+' <span class=add onclick="padd('+r.id+')">&times;</span></span></div>'});
 if(legs.length)h+='<div class=sv><span>'+legs.length+' legs &middot; <b>'+amer(dec)+'</b></span><span>$<input type=number id=stk value="'+stake+'" oninput="stake=+this.value;drawPar()" style="width:60px"> → <b>$'+(stake*dec).toFixed(0)+'</b></span></div>';
 if(multi.length)h+='<div class=sv style="color:var(--yl)">'+multi.length+' game(s) with 3+ legs: '+multi.join(', ')+' &middot; same-game legs move together</div>';
 h+='<div class=sv><input type=text id=pnm placeholder="ticket name"><span class=btn onclick="psv()">Save</span><span class=btn onclick="par=[];lsw(\'par\',par);draw()">Clear</span></div>';
 Object.keys(saved).forEach(function(n){var t=saved[n],tl=t.legs,d2=1;tl.forEach(function(x){d2*=pdec(x.price)});var rs=tl.map(function(x){var r=D.board[x.id];return r&&r.res?r.res.s:''});var out=rs.indexOf('MISS')>=0?'LOST':(rs.length&&rs.every(function(s){return s=='HIT'}))?'WON':'open';
  h+='<div class=sv><span><b>'+n+'</b> &middot; '+tl.length+' legs &middot; '+amer(d2)+' &middot; $'+t.stake+' &middot; <span class="st '+(out=='WON'?'hi':out=='LOST'?'lo':'md')+'">'+out+'</span><div style="font-size:11px">'+tl.map(function(x){return x.player+' o'+x.pt}).join(' · ')+'</div></span><span><span class=btn onclick="delete saved[\''+n+'\'];lsw(\'tickets\',saved);drawPar()">Delete</span></span></div>'});
 el.innerHTML=h}
function psv(){var n=(document.getElementById('pnm').value||'').trim()||('Ticket '+(Object.keys(saved).length+1));if(!par.length)return;saved[n]={stake:stake,legs:par.map(function(i){var r=D.board[i];return {id:i,player:r.player,pt:r.pt,price:r.price,mkt:r.mkt}})};lsw('tickets',saved);par=[];lsw('par',par);draw()}
/* ---- ESPN results + injuries ---- */
function gv(){return ls('voids',{})}function applyVoid(){var v=gv();D.board.forEach(function(r){if(v[r.id]&&r.res&&(r.res.s=='HIT'||r.res.s=='MISS'))r.res={s:'VOID',t:'VOID (injured) - tap to undo',v0:r.res}})}function tvoid(id,ev){if(ev)ev.stopPropagation();var v=gv(),r=D.board[id];if(v[id]){delete v[id];if(r&&r.res&&r.res.v0)r.res=r.res.v0}else v[id]=1;lsw('voids',v);draw()}
function grade(){fetch('https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?seasontype=2&week='+WK+'&dates='+SEASON).then(function(r){return r.json()}).then(function(j){
 var evs=j.events||[],all=D.board,done=0;if(!evs.length){draw();return}
 evs.forEach(function(ev){var c=(ev.competitions||[])[0];if(!c){done++;return}var tms=(c.competitors||[]).map(function(x){return x.team&&x.team.abbreviation});var st=c.status&&c.status.type,fin=st&&st.completed,state=st&&st.state;
  var mine=all.filter(function(r){return tms.indexOf(ESPN[r.tm]||r.tm)>=0});if(!mine.length){done++;if(done==evs.length)draw();return}
  if(state=='pre'){var t=new Date(ev.date).toLocaleString([],{weekday:'short',hour:'numeric',minute:'2-digit'});mine.forEach(function(r){r.state='pre';r.res=null;r.ko=t});done++;if(done==evs.length)draw();return}
  mine.forEach(function(r){r.state=state});
  fetch('https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event='+ev.id).then(function(x){return x.json()}).then(function(s){
   var map={};((s.boxscore&&s.boxscore.players)||[]).forEach(function(tp){(tp.statistics||[]).forEach(function(cat){var kk=cat.keys||cat.labels||[];(cat.athletes||[]).forEach(function(a){var n=norm(a.athlete&&a.athlete.displayName),o={};kk.forEach(function(k,i){o[k]=(a.stats||[])[i]});map[n]=map[n]||{};map[n][cat.name]=o})})});
   mine.forEach(function(r){var grp=r.mkt=='passing_yards'?'passing':(r.mkt=='rushing_yards'?'rushing':'receiving');var e=map[norm(r.player)];if(!e){var _ln=norm(r.player.split(' ').slice(-1)[0]),_fi=norm(r.player)[0],_ks=Object.keys(map).filter(function(k){return k.slice(-_ln.length)==_ln&&k[0]==_fi});if(_ks.length==1)e=map[_ks[0]]}
    if(!e){r.res=fin?{s:'VOID',t:'VOID - no box score (DNP?)'}:{s:'LIVE',t:'LIVE 0'};return}if(!e[grp]){r.res=fin?{s:'MISS',t:'MISS 0'}:{s:'LIVE',t:'LIVE 0'};return}
    var o=e[grp],v=r.mkt=='receptions'?parseFloat(o.receptions!=null?o.receptions:o.REC):parseFloat(o.yards!=null?o.yards:(o.YDS!=null?o.YDS:o[grp+'Yards']));if(isNaN(v))v=0;
    if(v>r.pt)r.res={s:'HIT',t:'HIT '+v};else if(fin)r.res={s:'MISS',t:'MISS '+v};else r.res={s:'LIVE',t:'LIVE '+v+' · need '+Math.ceil(r.pt-v)}});
   done++;if(done==evs.length)draw()}).catch(function(){done++;if(done==evs.length)draw()})});
 setTimeout(draw,2000)}).catch(function(e){document.getElementById('note').textContent='Results unavailable ('+e+'). Picks and filters still work.'})}
function loadInj(){fetch('https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries').then(function(r){return r.json()}).then(function(j){(j.injuries||[]).forEach(function(t){(t.injuries||[]).forEach(function(i){var a=i.athlete||{};INJ[norm(a.displayName)]={s:i.status||'',d:(i.details||{}).type||''}})});
 var n=0;D.board.forEach(function(r){var x=INJ[norm(r.player)];if(!x)return;var s=x.s;if(s=='Out'||s=='Doubtful'||s=='Injured Reserve'){r.inj=s.toUpperCase()+(x.d?' ('+x.d+')':'');r.out=true;n++}else if(s=='Questionable'||s=='Day-To-Day'){r.inj='Q'+(x.d?' ('+x.d+')':'');n++}});
 document.getElementById('ijn').textContent='injuries live · '+n+' flagged';draw()}).catch(function(){document.getElementById('ijn').textContent='injuries: live pull failed, showing report-time flags'})}
/* ---- refresh lines: re-price every rung from DK, re-check the leg ---- */
function refreshLines(){var b=document.getElementById('rlb');if(!KEY){b.textContent='No API key in file';return}b.textContent='Pulling lines...';
 fetch('https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events?apiKey='+KEY).then(function(r){return r.json()}).then(function(evs){var n=0,done=0;if(!evs.length){b.textContent='No events';return}
  var mk=Object.keys(MKAPI).map(function(k){return MKAPI[k]}).join(',');
  evs.forEach(function(e){fetch('https://api.the-odds-api.com/v4/sports/americanfootball_nfl/events/'+e.id+'/odds?apiKey='+KEY+'&regions=us&bookmakers=draftkings&oddsFormat=american&markets='+mk).then(function(x){return x.json()}).then(function(o){
   (((o.bookmakers||[])[0]||{markets:[]}).markets||[]).forEach(function(m){var mk_=null;Object.keys(MKAPI).forEach(function(k){if(MKAPI[k]==m.key)mk_=k});(m.outcomes||[]).forEach(function(oc){if(oc.name!='Over')return;var pn=norm(oc.description);
    D.board.forEach(function(r){if(norm(r.player)==pn&&r.mkt==mk_){var kk=r.nk+'|'+r.mkt;NEWL[kk]=NEWL[kk]||{};NEWL[kk][oc.point]=oc.price;n++}})})});
   done++;if(done==evs.length){b.textContent='Lines updated ('+n+')';recheck();draw()}}).catch(function(){done++;if(done==evs.length){b.textContent='Lines partial';recheck();draw()}})})}).catch(function(){b.textContent='Lines failed'})}
function recheck(){D.board.forEach(function(r){var np_=NEWL[r.nk+'|'+r.mkt];if(!np_)return;var pr=np_[r.pt];
 if(pr==null){r.chk={s:'OUT',t:'OUT: rung gone'};return}r.price=pr;
 if(pr<-160)r.chk={s:'MOVE',t:'MOVE: now '+fp(pr)+' (outside ring)'};else if(Math.abs(pr-r.mprice)>=15&&r.pt==r.mpt)r.chk={s:'OK',t:'OK '+fp(pr)+' (was '+fp(r.mprice)+')'};else r.chk={s:'OK',t:'OK'}})}
function toXLS(){var d=rows(),cs=COLS.filter(function(c){return c[1]!='star'&&c[1]!='i'&&c[1]!='add'});var s='<table><tr>'+cs.map(function(c){return '<th>'+c[0]+'</th>'}).join('')+'<th>Read</th></tr>';
 d.forEach(function(r){s+='<tr>'+cs.map(function(c){var v=c[1]=='res'?(r.res?r.res.t:''):c[1]=='chk'?(r.chk?r.chk.t:''):c[1]=='hr'?(r.hr==null?'not called':Math.round(r.hr*100)+'%'):r[c[1]];return '<td>'+(v==null?'':v)+'</td>'}).join('')+'<td>'+r.read+'</td></tr>'});
 var bl=new Blob(['<html xmlns:x="urn:schemas-microsoft-com:office:excel"><head><meta charset="utf-8"></head><body>'+s+'</table></body></html>'],{type:'application/vnd.ms-excel'});var a=document.createElement('a');a.href=URL.createObjectURL(bl);a.download='week'+WK+'_board.xls';a.click()}
document.getElementById('note').innerHTML='Bets (called) = the legs the rules called this week. All looked at = every candidate the engine read, including the ones it did not call (dim rows, HR shows not called, the read says why). HR = that rule group\'s hit rate on weeks 3-5. Tap a row for the stat card, the read behind the leg, and the DK ladder: tap a rung to make it your leg (the parlay and grading use it; dashed = the model rung, faded = outside the -160 ring). &#9733; marks your bets for the tally. + adds to the parlay. Results from ESPN box scores every 2 min; injuries from ESPN every 10 min (Out/Doubtful struck out). Refresh lines re-prices every rung from DraftKings and marks the Check column. Recent form and Matchup ranks are data points, not graded.';
draw();grade();loadInj();setInterval(grade,120000);setInterval(loadInj,600000);
</script></body></html>'''
html=HTML.replace('__DATA__',json.dumps(DATA,default=str)).replace('__META__',META).replace('__KEY__',KEY).replace('__W__',str(W)).replace('__S__',str(SEASON))
open(f'{OUT}/index.html','w').write(html); open(f'{OUT}/week{W}_board.html','w').write(html)
with zipfile.ZipFile(f'{OUT}/week{W}_site.zip','w',zipfile.ZIP_DEFLATED) as z: z.writestr('index.html',html)
say(f'wrote {OUT}/index.html + week{W}_board.html + week{W}_site.zip ({len(html)//1024} KB) | legs {len(rows)} | form rows {len(FORM)} | matchup rows {len(MATCH)} | odds key {"yes" if KEY else "NO"}')
