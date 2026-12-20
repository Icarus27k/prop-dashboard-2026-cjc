# LIVE BOARD WEEK 10 v24 (Nov 13) - calls ONLY the groups that held up when tested on weeks they were not picked on.
#  Walk-forward test (rule picked on earlier weeks, graded on the next week, weeks 6-9):
#    RB rush  : week 6 read (2 of 3) + carries not falling (last 2 games >= 90% of his season average)   15-6 live, 32-9 weeks 3-9
#    QB pass  : week 6 read + price -140 or shorter + attempts not falling (same 90% rule)                 8-2 live, 16-4 weeks 3-9
#    QB rush  : SHOWN, NOT CALLED (7-10 walk-forward, 8-15 live boards)
#    WR/TE    : SHOWN, NOT CALLED (11-20 walk-forward, 18-26 live boards) - depth chart adds off with it
#  Everything else is the week 9 file (v23). Trained through week 9; week 10 DK lines.
#  FAST=True before running = skip the 14 min PFF pull (use for the Sunday morning re-run after inactives).
from google.colab import drive; drive.mount('/content/drive')
_fast=globals().get('FAST',False)
_v=open('/content/drive/MyDrive/PFF/live_board_wk9_run_v23.py').read()
assert _v.count("exec(compile(_src,'v23','exec'))")==1; _v=_v.replace("exec(compile(_src,'v23','exec'))","")
exec(compile(_v,'v23wrap','exec'))
W10_PATCHES=[
 ["    R=pd.DataFrame(rows); globals()['RALL']=R.copy()\n",
  "    R=pd.DataFrame(rows); globals()['RALL']=R.copy()\n    _vc={'passing_yards':'attempts','rushing_yards':'carries','receiving_yards':'targets','receptions':'targets'}\n    def _vt(r):\n        h=PS[(PS.nk==r.nk)&(PS.gidx<r.gidx)&(PS.season==2026)].sort_values('gidx')[_vc[r.stat]].values\n        return (h[-2:].mean()/h.mean()) if len(h) and h.mean()>0 else np.nan\n    R['voltr']=R.apply(_vt,axis=1)\n"],
 ["keep=(R.grp.isin(['WR/TE','WR/TE 2nd rung'])&(R.role!='SLOT')","keep=(R.grp.isin(['WR/TE','WR/TE 2nd rung'])&(R.role=='_not_called_')"],
 ["((R.f_total==1)|(R.f_eff==1)))","((R.f_total==1)|(R.f_eff==1))&(R.price<=-140)&(R.voltr>=0.9))"],
 ["((R.grp=='QB rush')&(R.rung==0)&","((R.grp=='QB rush')&(R.rung<0)&"],
 ["+R.f_ypc45.fillna(0))>=2)","+R.f_ypc45.fillna(0))>=2)&(R.voltr>=0.9)"],
 ["_A=_RD[(_RD.gidx==_W)&","_A=_RD[(_RD.gidx<0)&"]]
V24=[["WK=202609","WK=202610"],
     ["SKIP_PREP=True; SKIP_LINES=False; RUN_TEST=False",("SKIP_PREP=True" if _fast else "SKIP_PREP=False")+"; SKIP_LINES=False; RUN_TEST=False"],
     ["ENG=patch(ENG,DEPTH_PATCHES,'depth')","ENG=patch(ENG,DEPTH_PATCHES,'depth')\nfor _p in W10_PATCHES: assert ENG.count(_p[0])==1, 'v24 engine target not found: '+_p[0][:50]\nENG=patch(ENG,W10_PATCHES,'wk10')"]]
for _a,_b in V24:
    assert _src.count(_a)==1, 'v24 patch target not found: '+_a[:60]
    _src=_src.replace(_a,_b,1)
exec(compile(_src,'v24','exec'))
import pandas as _pd
_c=_pd.read_csv(f'{D}/live_board_board_{WK}.csv')
print('\n'+'='*90+f'\nWEEK {WK%100} CALLED LEGS: {len(_c)}  ->',_c.grp.value_counts().to_dict(),'\n'+'='*90)
print(_c[['team','opp','player','grp','stat','point','price','main_point','l4_med','read']].to_string(index=False))
