import pandas as pd, datetime as dt
from pybaseball import statcast
frames, fails = [], []
d = dt.date(2026,9,28)
while d <= dt.date(2026,11,2):
    s = d.isoformat()
    try:
        x = statcast(s, s, verbose=False)
        if x is not None and len(x): frames.append(x)
    except Exception as e:
        fails.append((s, repr(e)[:80]))
    d += dt.timedelta(days=1)
df = pd.concat(frames, ignore_index=True)
ps = df[df['game_type'].isin(['F','D','L','W'])]
ps.to_parquet('all_postseason_2026.parquet', index=False)
print('fails', fails)
print(len(ps), ps.groupby('game_type')['game_pk'].nunique().to_dict(), ps['game_date'].min(), ps['game_date'].max())
