import pandas as pd, numpy as np, glob
from scipy import stats
from pybaseball import playerid_reverse_lookup
pd.set_option('display.width', 250)
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('rs_daily/*.parquet'))], ignore_index=True)
df = df[df.game_type == 'R']
print('RS pitches', len(df), 'games', df.game_pk.nunique(), df.game_date.min(), df.game_date.max())
SW = {'foul':'foul','foul_tip':'tip','swinging_strike':'whiff','swinging_strike_blocked':'whiff','hit_into_play':'inplay'}
s = df[(df.strikes == 2) & df.description.isin(SW)].copy(); s['r'] = s.description.map(SW)
s['inzone'] = s.zone.between(1, 9); s['hard'] = s.bat_speed >= 75
s['half'] = np.where(pd.to_datetime(s.game_date) < '2026-06-25', 1, 2)
def agg(g):
    n = len(g); return pd.Series(dict(n=n, foul=(g.r=='foul').mean(), whiff=(g.r.isin(['whiff','tip'])).mean(), inplay=(g.r=='inplay').mean(),
        bs=g.bat_speed.mean(), z_n=g.inzone.sum(), z_foul=(g.r[g.inzone]=='foul').mean(), o_foul=(g.r[~g.inzone]=='foul').mean(),
        hard_n=g.hard.sum(), hard_foul=(g.r[g.hard]=='foul').mean(), hard_whiff=(g.r[g.hard].isin(['whiff','tip'])).mean(),
        fast_share=g.hard.mean()))
B = s.groupby('batter').apply(agg, include_groups=False)
B = B[B.n >= 200].copy()
nm = playerid_reverse_lookup(B.index.tolist(), key_type='mlbam'); B['name'] = B.index.map(dict(zip(nm.key_mlbam, nm.name_first.str.title()+' '+nm.name_last.str.title())))
lg = agg(s); print('league 2S swings:', lg.round(3).to_dict())
print('qualified batters', len(B))
def rank(c, pid, asc=False):
    v = B.loc[pid, c]; return int(((B[c] < v) if asc else (B[c] > v)).sum() + 1)
for pid in (641343, 694192):
    r = B.loc[pid]; print(f"\n{r['name']}: n={r.n:.0f} foul {r.foul:.3f} (rank {rank('foul',pid)}/{len(B)}) whiff {r.whiff:.3f} (rank low {rank('whiff',pid,True)}) inplay {r.inplay:.3f} bs {r.bs:.1f}")
    print(f"   in-zone foul {r.z_foul:.3f} rank {rank('z_foul',pid)} | out-zone foul {r.o_foul:.3f} rank {rank('o_foul',pid)} | fast-swing(>=75) share {r.fast_share:.3f}; n {r.hard_n:.0f}: foul {r.hard_foul:.3f} rank {rank('hard_foul',pid)}  whiff {r.hard_whiff:.3f}")
    # binomial CI and test vs league
    k = round(r.foul*r.n); ci = stats.binomtest(k, int(r.n)).proportion_ci(); print(f'   foul 95%CI [{ci.low:.3f},{ci.high:.3f}] vs league {lg.foul:.3f} p={stats.binomtest(k,int(r.n),lg.foul).pvalue:.3g}')
# speed-foul tradeoff: regression of foul rate on avg 2S bat speed across batters; residual for Bauers
sl, ic, rr, pp, _ = stats.linregress(B.bs, B.foul); B['foul_resid'] = B.foul - (ic + sl*B.bs)
print(f'\nacross batters: foul ~ bs slope {sl:.4f}/mph r={rr:.3f} p={pp:.3g}')
sl2, ic2, rr2, *_ = stats.linregress(B.bs, B.whiff); print(f'whiff ~ bs slope {sl2:.4f} r={rr2:.3f}')
for pid in (641343, 694192): print(B.loc[pid,'name'], 'foul resid vs speed-expected', round(B.loc[pid,'foul_resid'],3), 'rank', int((B.foul_resid > B.loc[pid,'foul_resid']).sum()+1))
print(B.sort_values('foul', ascending=False).head(10)[['name','n','foul','whiff','inplay','bs','hard_foul']].round(3).to_string())
print('fast hitters (2S bs>=74) by hard-swing foul:'); print(B[B.bs>=74].sort_values('hard_foul',ascending=False).head(10)[['name','n','bs','hard_n','hard_foul','hard_whiff']].round(3).to_string())
# split-half reliability
H = s.groupby(['batter','half']).apply(lambda g: pd.Series(dict(n=len(g), foul=(g.r=='foul').mean(), whiff=g.r.isin(['whiff','tip']).mean(),
     hard_foul=(g.r[g.hard]=='foul').mean())), include_groups=False).unstack()
H = H[(H[('n',1)] >= 80) & (H[('n',2)] >= 80)]
for c in ['foul','whiff','hard_foul']:
    r = H[(c,1)].corr(H[(c,2)]); print(f'split-half {c}: r={r:.3f} SB={2*r/(1+r):.3f} (n={len(H)})')
B.to_csv('league_2s_foul.csv', encoding='utf-8-sig')
