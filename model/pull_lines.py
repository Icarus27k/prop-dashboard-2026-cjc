# WEEK 14 LIVE LADDERS - DraftKings alternate markets, current odds. Same schema as every alt_lines_wk*_live file.
# Cost: ~4 credits per game (one call, 4 markets) -> ~60 credits for the week.
# Writes: PFF/lines/alt_lines_wk14_live.parquet and .csv  (Claude reads these straight out of Drive)
import os, json, time, getpass, requests, pandas as pd
from google.colab import drive; drive.mount('/content/drive')
ROOT='/content/drive/MyDrive/PFF'; LD=f'{ROOT}/lines'; RAWL=f'{LD}/raw_live'; os.makedirs(RAWL,exist_ok=True)
SEASON,WEEK=2026,14
MARKETS=['player_reception_yds_alternate','player_receptions_alternate','player_rush_yds_alternate','player_pass_yds_alternate']
KEY=None
for p in (f'{ROOT}/odds_key.txt','/content/drive/MyDrive/nfl/odds_key.txt'):
    if os.path.exists(p): KEY=open(p).read().strip(); break
if not KEY: KEY=getpass.getpass('Odds API key: ').strip(); open(f'{ROOT}/odds_key.txt','w').write(KEY)
BASE='https://api.the-odds-api.com/v4'; SPORT='americanfootball_nfl'
def get(path,params):
    for i in range(4):
        r=requests.get(BASE+path,params={**params,'apiKey':KEY},timeout=60)
        if r.status_code==429: time.sleep(10*(i+1)); continue
        return r
    return r
try:
    import nflreadpy as nfl; sched=nfl.load_schedules([SEASON]).to_pandas()
except Exception:
    sched=pd.read_parquet(f'{ROOT}/nflverse/schedules.parquet')
g=sched[(sched.season==SEASON)&(sched.week==WEEK)&(sched.game_type=='REG')]
print(f'week {WEEK}: {len(g)} games on the schedule')
FULL={'ARI':'Arizona Cardinals','ATL':'Atlanta Falcons','BAL':'Baltimore Ravens','BUF':'Buffalo Bills','CAR':'Carolina Panthers','CHI':'Chicago Bears','CIN':'Cincinnati Bengals','CLE':'Cleveland Browns','DAL':'Dallas Cowboys','DEN':'Denver Broncos','DET':'Detroit Lions','GB':'Green Bay Packers','HOU':'Houston Texans','IND':'Indianapolis Colts','JAX':'Jacksonville Jaguars','KC':'Kansas City Chiefs','LA':'Los Angeles Rams','LAR':'Los Angeles Rams','LAC':'Los Angeles Chargers','LV':'Las Vegas Raiders','MIA':'Miami Dolphins','MIN':'Minnesota Vikings','NE':'New England Patriots','NO':'New Orleans Saints','NYG':'New York Giants','NYJ':'New York Jets','PHI':'Philadelphia Eagles','PIT':'Pittsburgh Steelers','SEA':'Seattle Seahawks','SF':'San Francisco 49ers','TB':'Tampa Bay Buccaneers','TEN':'Tennessee Titans','WAS':'Washington Commanders'}
norm=lambda n: str(n).lower().replace('.','').strip()
ev=get(f'/sports/{SPORT}/events',{}).json(); print('events listed:',len(ev))
rows=[]; n=0
for _,r in g.iterrows():
    e=next((e for e in ev if norm(e['home_team'])==norm(FULL[r.home_team]) and norm(e['away_team'])==norm(FULL[r.away_team])),None)
    if e is None: print('  no event for',r.away_team,'@',r.home_team,'(already kicked off?)'); continue
    resp=get(f'/sports/{SPORT}/events/{e["id"]}/odds',{'regions':'us','markets':','.join(MARKETS),'oddsFormat':'american','bookmakers':'draftkings'})
    if resp.status_code!=200: print('  failed',r.away_team,'@',r.home_team,resp.status_code,resp.text[:100]); continue
    data=resp.json(); json.dump(data,open(f'{RAWL}/{SEASON}_w{WEEK}_{e["id"]}.json','w')); n+=1; ts=pd.Timestamp.utcnow().isoformat()
    for bk in data.get('bookmakers',[]):
        for mk in bk.get('markets',[]):
            for oc in mk.get('outcomes',[]):
                rows.append({'season':SEASON,'week':WEEK,'game_id':r.game_id,'event_id':e['id'],'snapshot':ts,'book':bk.get('key'),'market':mk.get('key'),
                             'player':oc.get('description'),'side':oc.get('name'),'point':oc.get('point'),'price':oc.get('price')})
    print(f'  {r.away_team}@{r.home_team}: {sum(len(m.get("outcomes",[])) for b in data.get("bookmakers",[]) for m in b.get("markets",[]))} rows | credits remaining {resp.headers.get("x-requests-remaining")}')
    time.sleep(0.3)
L=pd.DataFrame(rows)
L.to_parquet(f'{LD}/alt_lines_wk{WEEK}_live.parquet',index=False); L.to_csv(f'{LD}/alt_lines_wk{WEEK}_live.csv',index=False)
print(f'\nsaved lines/alt_lines_wk{WEEK}_live.parquet: {len(L):,} rows, {L.game_id.nunique()} games, {L.player.nunique()} players')
print(L[L.side=='Over'].groupby('market').size().to_string())
