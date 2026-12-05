import pandas as pd, datetime as dt, os
from pybaseball import statcast
KEEP = ['game_date','game_pk','game_type','at_bat_number','pitch_number','batter','pitcher','stand','p_throws','balls','strikes',
        'description','events','pitch_type','release_speed','plate_x','plate_z','zone','sz_top','sz_bot','bat_speed','swing_length',
        'launch_speed','launch_angle','home_team','away_team','inning_topbot']
d, fails = dt.date(2026,3,20), []
while d <= dt.date(2026,9,28):
    f = f'rs_daily/{d}.parquet'
    if not os.path.exists(f):
        for attempt in range(3):
            try:
                x = statcast(d.isoformat(), d.isoformat(), verbose=False)
                if x is None or not len(x): x = pd.DataFrame(columns=KEEP)
                x[[c for c in KEEP if c in x.columns]].to_parquet(f, index=False); break
            except Exception as e:
                if attempt == 2: fails.append((str(d), repr(e)[:80]))
    d += dt.timedelta(days=1)
print('fails', fails)
