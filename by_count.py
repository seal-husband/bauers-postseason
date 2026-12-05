import pandas as pd, numpy as np, glob
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
rows = []
for f in sorted(glob.glob('bycount/c*.csv')):
    b, s = int(f[-6]), int(f[-5])
    d = pd.read_csv(f, encoding='utf-8-sig')
    for c in ['avg_bat_speed','swing_length']: d[c] = pd.to_numeric(d[c])
    d = d[d.swings_competitive > 0]
    d['all_sw'] = d.swings_competitive / d.percent_swings_competitive
    w = d.swings_competitive
    me = d[d.id == 641343]
    rows.append(dict(count=f'{b}-{s}', lg_bs=np.average(d.avg_bat_speed, weights=w), lg_len=np.average(d.swing_length, weights=w),
        lg_comp=w.sum()/d.all_sw.sum(), lg_n=int(d.all_sw.sum()),
        jb_bs=me.avg_bat_speed.iloc[0] if len(me) else np.nan, jb_len=me.swing_length.iloc[0] if len(me) else np.nan,
        jb_comp=me.percent_swings_competitive.iloc[0] if len(me) else np.nan, jb_n=int(round(me.all_sw.iloc[0])) if len(me) else 0))
t = pd.DataFrame(rows)
# Bauers all-swing (no competitive filter) from own pitch data
rs = pd.read_parquet('bauers_rs2026.parquet'); s = rs[rs.description.isin(SW) & rs.bat_speed.notna()].copy()
s['count'] = s.balls.astype(str)+'-'+s.strikes.astype(str)
a = s.groupby('count').agg(jb_all_bs=('bat_speed','mean'), jb_all_sd=('bat_speed','std'), jb_all_n=('bat_speed','size'), jb_slow=('bat_speed', lambda x: (x<65).mean()))
t = t.merge(a, on='count'); t['jb_diff'] = t.jb_bs - t.lg_bs
lv = {'0-0':'中立','1-0':'有利','2-0':'有利','3-0':'有利','2-1':'有利','3-1':'有利','0-1':'不利','1-1':'中立','0-2':'不利','1-2':'不利','2-2':'不利','3-2':'2S'}
t['type'] = t['count'].map(lv)
pd.set_option('display.width', 250)
print(t.round(3).to_string(index=False))
t.to_csv('bat_speed_by_count.csv', index=False, encoding='utf-8-sig')
# summary by strikes
for k, g in t.groupby(t['count'].str[-1]):
    print('strikes', k, 'lg', round(np.average(g.lg_bs, weights=g.lg_n),2), 'lg comp%', round(np.average(g.lg_comp, weights=g.lg_n),3),
          'JB', round(np.average(g.jb_bs, weights=g.jb_n),2), 'JB comp%', round(np.average(g.jb_comp, weights=g.jb_n),3),
          'JB all', round(np.average(g.jb_all_bs, weights=g.jb_all_n),2), 'JB slow<65', round(np.average(g.jb_slow, weights=g.jb_all_n),3))
from scipy import stats
x0 = s[s.strikes<2].bat_speed; x2 = s[s.strikes==2].bat_speed
print('JB all-swings <2S vs 2S', round(x0.mean(),2), round(x2.mean(),2), stats.mannwhitneyu(x0,x2))
