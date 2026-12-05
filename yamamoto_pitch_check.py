"""山本由伸の10/12（NLCS第2戦）の球質を2026年レギュラーシーズンと比べる（tipping_check.py の補足）"""
import os, pandas as pd
from pybaseball import statcast_pitcher
f = 'yamamoto_2026.parquet'
if not os.path.exists(f):
    statcast_pitcher('2026-03-20', '2026-11-02', 808967).to_parquet(f, index=False)
y = pd.read_parquet(f)
y['g'] = y.game_date.astype(str)
y.loc[y.game_type == 'R', 'g'] = 'RS'
y = y[(y.g == 'RS') | (y.game_type != 'R') & (y.game_type != 'S')]
c = ['release_speed', 'pfx_x', 'pfx_z', 'release_extension', 'arm_angle', 'plate_z']
for pt in ['FF', 'FS', 'CU', 'FC', 'SI']:
    d = y[y.pitch_type == pt]
    t = d.groupby('g')[c].mean().round(2); t['n'] = d.groupby('g').size()
    print(pt); print(t.to_string())
