import pandas as pd
from pybaseball import playerid_reverse_lookup
ps = pd.read_parquet('all_postseason_2026.parquet')
g = ps.groupby('game_pk').size(); print('pitches/game min-max', g.min(), g.max())
pa = ps.groupby(['game_pk','at_bat_number']).agg(date=('game_date','first'), gt=('game_type','first'),
    home=('home_team','first'), away=('away_team','first'), top=('inning_topbot','first'), inning=('inning','first'),
    batter=('batter','first'), pitcher=('pitcher','first'), n=('pitch_number','max'), npitch=('pitch_number','size'),
    ev=('events', lambda s: s.dropna().iloc[-1] if s.notna().any() else None)).reset_index()
print('PA total', len(pa), ' n!=npitch', (pa.n != pa.npitch).sum())
pa['bat_team'] = pa.apply(lambda r: r.away if r.top=='Top' else r.home, axis=1)
pa['pit_team'] = pa.apply(lambda r: r.home if r.top=='Top' else r.away, axis=1)
ids = pd.unique(pd.concat([pa.batter, pa.pitcher]))
nm = playerid_reverse_lookup(ids.tolist(), key_type='mlbam')
nm = dict(zip(nm.key_mlbam, nm.name_first.str.title()+' '+nm.name_last.str.title()))
pa['batter_name'] = pa.batter.map(nm); pa['pitcher_name'] = pa.pitcher.map(nm)
print(pa['n'].value_counts().sort_index().tail(10).to_string())
L = pa[pa.n >= 10].sort_values(['date','game_pk','at_bat_number'])
L['date'] = pd.to_datetime(L.date).dt.strftime('%m-%d'); L['round']=L['gt'].map({'F':'WC','D':'DS','L':'LCS','W':'WS'})
L['inn'] = L.inning.astype(str) + L.top.map({'Top':'表','Bot':'裏'})
out = L[['date','round','bat_team','batter_name','pit_team','pitcher_name','inn','n','ev']]
print(len(out)); print(out.to_string(index=False))
out.to_csv('ps2026_10plus_pitch_PAs.csv', index=False, encoding='utf-8-sig')
print(out.batter_name.value_counts().head().to_string())
print('share', len(out)/len(pa))
