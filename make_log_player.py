"""全PS全球データから任意打者の1球1行ログを作る (usage: make_log_player.py <mlbam_id> <outfile>)"""
import sys, pandas as pd
from pybaseball import playerid_reverse_lookup
pid, outfile = int(sys.argv[1]), sys.argv[2]
ps = pd.read_parquet('all_postseason_2026.parquet')
ps = ps[ps['batter'] == pid].copy()
nm = playerid_reverse_lookup(ps['pitcher'].unique().tolist(), key_type='mlbam')
nm = dict(zip(nm.key_mlbam, nm.name_first.str.title() + ' ' + nm.name_last.str.title()))
ps['pitcher_name'] = ps['pitcher'].map(nm)
assert ps['pitcher_name'].notna().all()
ps['round'] = ps['game_type'].map({'F':'WC','D':'DS','L':'LCS','W':'WS'})
top = ps['inning_topbot'].eq('Top')
ps['team'] = ps['away_team'].where(top, ps['home_team'])
ps['opp'] = ps['home_team'].where(top, ps['away_team'])
ps['H/A'] = top.map({True:'A', False:'H'})
ps['inning'] = ps['inning'].astype(str) + ps['inning_topbot'].map({'Top':'表','Bot':'裏'})
ps['count'] = ps['balls'].astype(str) + '-' + ps['strikes'].astype(str)
ps['runners'] = ps.apply(lambda r: ''.join(b for b,c in zip('123',['on_1b','on_2b','on_3b']) if pd.notna(r[c])) or '-', axis=1)
ps['score(team-opp)'] = ps['bat_score'].astype(str) + '-' + ps['fld_score'].astype(str)
ps = ps.sort_values(['game_date','game_pk','at_bat_number','pitch_number']).reset_index(drop=True)
ps['PA_no'] = (ps['pitch_number'] == 1).cumsum()
ps['date'] = pd.to_datetime(ps['game_date']).dt.strftime('%Y-%m-%d')
cols = {'date':'date','round':'round','team':'team','opp':'opp','H/A':'H/A','PA_no':'PA_no','inning':'inning',
 'outs_when_up':'outs','runners':'runners','score(team-opp)':'score(team-opp)','pitcher_name':'pitcher',
 'p_throws':'p_throws','stand':'bat_side','pitch_number':'pitch_no','count':'count','pitch_type':'pitch_type',
 'pitch_name':'pitch_name','release_speed':'mph','zone':'zone','description':'pitch_result','events':'PA_event',
 'launch_speed':'EV','launch_angle':'LA','estimated_woba_using_speedangle':'xwOBA','des':'play_description'}
out = ps[list(cols)].rename(columns=cols)
out.to_csv(outfile, index=False, encoding='utf-8-sig')
pa = out.groupby('PA_no').agg(r=('round','first'), g=('date','first'), n=('pitch_no','max'), ev=('PA_event','last'))
assert (out.groupby('PA_no')['PA_event'].count() == 1).all()
print(outfile, 'pitches', len(out), 'PA', len(pa), 'games', pa.g.nunique(), out.team.unique())
print(out.groupby(['round','opp']).agg(G=('date','nunique'), PA=('PA_no','nunique'), P=('pitch_no','size')).to_string())
print(pa.ev.value_counts().to_dict())
