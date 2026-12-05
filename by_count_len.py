import pandas as pd, numpy as np
from scipy import stats
t = pd.read_csv('bat_speed_by_count.csv')
for k, g in t.groupby(t['count'].str[-1]):
    print('strikes', k, 'lg len', round(np.average(g.lg_len, weights=g.lg_n),3), 'JB len', round(np.average(g.jb_len, weights=g.jb_n),3))
SW = ['foul','foul_tip','swinging_strike','swinging_strike_blocked','hit_into_play']
rs = pd.read_parquet('bauers_rs2026.parquet'); s = rs[rs.description.isin(SW) & rs.swing_length.notna()].copy()
s['S'] = s.strikes
print(s.groupby('S').agg(n=('swing_length','size'), len_mean=('swing_length','mean'), len_sd=('swing_length','std'), short7=('swing_length', lambda x:(x<7).mean()), bs=('bat_speed','mean')).round(3))
print('len <2S vs 2S', stats.mannwhitneyu(s[s.S<2].swing_length, s[s.S==2].swing_length).pvalue)
# what does drive his length? height, horizontal, velo, pitch class
s['height'] = pd.cut(s.plate_z, [-9,2.0,2.8,3.4,9], labels=['low<2.0','mid2.0-2.8','upper2.8-3.4','high>3.4'])
s['inout'] = pd.cut(s.plate_x, [-9,-0.3,0.3,9], labels=['away(-x)','middle','in(+x)'])  # LHB: +x = inside? check below
s['cls'] = s.pitch_type.map(lambda p: 'FB' if p in ('FF','SI','FC') else ('BR' if p in ('SL','ST','CU','KC','SV') else 'OS'))
s['velo'] = pd.cut(s.release_speed, [0,85,92,95,120], labels=['<85','85-92','92-95','95+'])
for c in ['height','inout','cls','velo']:
    print(s.groupby(c, observed=True).agg(n=('swing_length','size'), len=('swing_length','mean'), bs=('bat_speed','mean')).round(2).to_string())
import statsmodels.formula.api as smf
m = smf.ols('swing_length ~ plate_z + I(plate_z**2) + plate_x + release_speed + C(strikes) + C(balls)', s).fit()
print(m.summary().tables[1]); print('R2', round(m.rsquared,3))
