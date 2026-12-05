import pandas as pd
from pybaseball import playerid_reverse_lookup
ps = pd.read_parquet('bauers_postseason_2026.parquet')
names = playerid_reverse_lookup(ps['pitcher'].unique().tolist(), key_type='mlbam')
names['pitcher_name'] = names['name_first'].str.title() + ' ' + names['name_last'].str.title()
ps = ps.merge(names[['key_mlbam','pitcher_name']], left_on='pitcher', right_on='key_mlbam', how='left')
print('missing pitcher names:', ps['pitcher_name'].isna().sum())
ps['round'] = ps['game_type'].map({'D':'NLDS','L':'NLCS','W':'WS'})
ps['opponent'] = ps.apply(lambda r: r['away_team'] if r['home_team']=='MIL' else r['home_team'], axis=1)
ps['home_away'] = ps['home_team'].eq('MIL').map({True:'H', False:'A'})
ps['inning_half'] = ps['inning'].astype(str) + ps['inning_topbot'].map({'Top':'表','Bot':'裏'})
ps['count'] = ps['balls'].astype(str) + '-' + ps['strikes'].astype(str)
ps['runners'] = ps.apply(lambda r: ''.join(b for b,c in zip('123',['on_1b','on_2b','on_3b']) if pd.notna(r[c])) or '-', axis=1)
ps['score_MIL_opp'] = ps.apply(lambda r: f"{r['bat_score']}-{r['fld_score']}", axis=1)
ps = ps.sort_values(['game_date','game_pk','at_bat_number','pitch_number']).reset_index(drop=True)
ps['PA_no'] = (ps['pitch_number'] == 1).cumsum()
cols = {'game_date':'date','round':'round','opponent':'opp','home_away':'H/A','PA_no':'PA_no',
 'inning_half':'inning','outs_when_up':'outs','runners':'runners','score_MIL_opp':'score(MIL-opp)',
 'pitcher_name':'pitcher','p_throws':'p_throws','stand':'bat_side','pitch_number':'pitch_no','count':'count',
 'pitch_type':'pitch_type','pitch_name':'pitch_name','release_speed':'mph','zone':'zone',
 'description':'pitch_result','events':'PA_event','launch_speed':'EV','launch_angle':'LA',
 'estimated_woba_using_speedangle':'xwOBA','des':'play_description'}
out = ps[list(cols)].rename(columns=cols)
out['date'] = pd.to_datetime(out['date']).dt.strftime('%Y-%m-%d')
out.to_csv('bauers_ps2026_pitch_log.csv', index=False, encoding='utf-8-sig')
print(out.shape, out['PA_no'].min(), out['PA_no'].max())
print(out.groupby(['round','opp'])['pitcher'].nunique())
