"""Savant のバットトラッキング・リーダーボード（2026年レギュラーシーズン、打者）を取得する。
全体 -> savant_battracking_2026.csv、カウント別 -> bycount/c{ボール}{ストライク}.csv"""
import os, urllib.request
BASE = ('https://baseballsavant.mlb.com/leaderboard/bat-tracking?count={c}&dateStart=2026-03-01&dateEnd=2026-09-30'
        '&gameType=Regular&minSwings=1&minGroupSwings=1&type=batter&csv=true')
def get(c, out):
    req = urllib.request.Request(BASE.format(c=c), headers={'User-Agent': 'Mozilla/5.0'})
    open(out, 'wb').write(urllib.request.urlopen(req).read())
os.makedirs('bycount', exist_ok=True)
get('', 'savant_battracking_2026.csv')
for b in range(4):
    for s in range(3):
        get(f'{b}{s}', f'bycount/c{b}{s}.csv')
print('done')
