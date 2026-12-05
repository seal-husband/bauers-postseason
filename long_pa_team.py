import pandas as pd, glob
from scipy import stats
pd.set_option('display.width', 250)
fr = [pd.read_parquet(f) for f in sorted(glob.glob('rs_daily/*.parquet'))]
rs = pd.concat([f for f in fr if len(f)], ignore_index=True); rs = rs[rs.game_type == 'R']
P = rs.groupby(['game_pk','at_bat_number']).agg(home=('home_team','first'), away=('away_team','first'), top=('inning_topbot','first'),
    n=('pitch_number','max'), ev=('events', lambda s: s.dropna().iloc[-1] if s.notna().any() else None)).reset_index()
P['bat'] = P.away.where(P.top == 'Top', P.home); P['fld'] = P.home.where(P.top == 'Top', P.away)
P['L'] = P.n >= 10
lg = P.L.mean()
def team(side):
    t = P.groupby(side).agg(G=('game_pk','nunique'), PA=('n','size'), L10=('L','sum'), ppa=('n','mean'),
        win=('ev', lambda s: 0)).drop(columns='win')
    t['rate%'] = t.L10 / t.PA * 100
    t['p'] = [stats.binomtest(int(k), int(n), lg).pvalue for k, n in zip(t.L10, t.PA)]
    return t.sort_values('L10', ascending=False)
B = team('bat'); F = team('fld')
# outcomes of 10+ by batting team
Lp = P[P.L]
o = Lp.assign(res=Lp.ev.map(lambda e: 'BB' if e in ('walk','hit_by_pitch','catcher_interf') else ('K' if e and 'strikeout' in e else ('H' if e in ('single','double','triple','home_run') else 'out')))).groupby('bat').res.value_counts().unstack(fill_value=0)
B = B.join(o)
print('league rate %.3f%%, total %d' % (lg*100, P.L.sum()))
print('=== 打撃側 (bat team) ==='); print(B.round(3).to_string())
print('=== 投手側 (fielding team) ==='); print(F.round(3).to_string())
print('corr bat 10+ rate vs pitches/PA', round(B['rate%'].corr(B.ppa),3))
# dispersion test: are team differences beyond binomial noise?
for nm, T in [('bat', B), ('fld', F)]:
    exp = T.PA * lg; chi = (((T.L10 - exp)**2) / (exp*(1-lg))).sum()
    print(nm, 'chi2 %.1f df %d p=%.3g' % (chi, len(T)-1, stats.chi2.sf(chi, len(T)-1)))
B.to_csv('rs2026_10plus_by_team_bat.csv', encoding='utf-8-sig'); F.to_csv('rs2026_10plus_by_team_pitch.csv', encoding='utf-8-sig')
