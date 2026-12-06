"""
Build this project's Statcast files from statcast-data instead of fetching them from Baseball Savant.

statcast-data (a separate, private repository) holds one parquet per season with every
regular-season and postseason pitch (all 119 Savant columns, bat tracking included). This
script cuts out what the analysis scripts here read, in the same file names, columns and
types the pybaseball fetch scripts wrote:

  bauers_postseason_2026.parquet   Bauers' 2026 postseason pitches (fetch.py)
  all_postseason_2026.parquet      every 2026 postseason pitch (fetch_all_ps.py)
  rs_daily/YYYY-MM-DD.parquet      every pitch, one file per day, March 20 - September 28 (fetch_rs_all.py)
  bauers_rs2026.parquet            Bauers' 2026 regular-season pitches (swing_yamamoto.py fetched it)

With --batter ID TAG it also writes TAG_rs2026.parquet, the file swing_profile.py would fetch
for that batter (e.g. --batter 694192 chourio).

Not in statcast-data: the Savant leaderboards (fetch_savant.py: savant_battracking_2026.csv,
bycount/). Fetch those as before.

Differences from the pybaseball files: statcast-data has no spring-training games (game_type S),
so rs_daily/ has no rows before opening day; every analysis keeps game_type == "R" only. Savant
revises some values after the fact, so numbers can move slightly from the original run.

Where statcast-data is: the environment variable STATCAST_DATA, or else statcast-data/data
next to this repository. Existing files are kept unless --force is given.

Usage (run at the top of this repository, like the other scripts):
    python from_statcast_data.py
    python from_statcast_data.py --batter 694192 chourio
"""
import os, sys, argparse, datetime as dt
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.environ.get("STATCAST_DATA", os.path.join(os.path.dirname(REPO), "statcast-data", "data"))

BAUERS = 641343
POST = ["F", "D", "L", "W"]
KEEP = ['game_date', 'game_pk', 'game_type', 'at_bat_number', 'pitch_number', 'batter', 'pitcher', 'stand',
        'p_throws', 'balls', 'strikes', 'description', 'events', 'pitch_type', 'release_speed', 'plate_x',
        'plate_z', 'zone', 'sz_top', 'sz_bot', 'bat_speed', 'swing_length', 'launch_speed', 'launch_angle',
        'home_team', 'away_team', 'inning_topbot']          # the columns fetch_rs_all.py kept
RS_FIRST, RS_LAST = dt.date(2026, 3, 20), dt.date(2026, 9, 28)


def season(year):
    path = os.path.join(SOURCE, "statcast_%d.parquet" % year)
    if not os.path.exists(path):
        sys.exit("見つからない: %s（statcast-data を隣に clone するか、STATCAST_DATA で場所を指定する）" % path)
    d = pd.read_parquet(path)
    d["game_date"] = pd.to_datetime(d["game_date"])       # pybaseball gives datetime64, not date
    for c in d.columns:                                    # and plain object strings with NaN, not pd.NA
        if isinstance(d[c].dtype, pd.StringDtype):
            d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d


def write(df, path, force, quiet=False):
    full = os.path.join(REPO, path)
    if os.path.exists(full) and not force:
        if not quiet:
            print("skip  %s（すでにある。作り直すなら --force）" % path)
        return False
    df.reset_index(drop=True).to_parquet(full, index=False)
    if not quiet:
        print("wrote %s: %d rows, game_type %s" % (path, len(df), df.game_type.value_counts().to_dict()))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite files that already exist")
    ap.add_argument("--batter", nargs=2, metavar=("ID", "TAG"), help="also write TAG_rs2026.parquet for this batter")
    a = ap.parse_args()
    print("statcast-data:", SOURCE)
    d = season(2026)

    post = d[d.game_type.isin(POST)]
    write(post[post.batter == BAUERS], "bauers_postseason_2026.parquet", a.force)
    write(post, "all_postseason_2026.parquet", a.force)

    rs = d[(d.game_type == "R") & (d.game_date.dt.date >= RS_FIRST) & (d.game_date.dt.date <= RS_LAST)]
    write(rs[rs.batter == BAUERS], "bauers_rs2026.parquet", a.force)
    if a.batter:
        write(rs[rs.batter == int(a.batter[0])], "%s_rs2026.parquet" % a.batter[1], a.force)

    # rs_daily/: one file per day, as fetch_rs_all.py left it (an empty file with the columns on days without games)
    os.makedirs(os.path.join(REPO, "rs_daily"), exist_ok=True)
    day_rows = {k: g for k, g in d.groupby(d.game_date.dt.date)}
    n = 0
    day = RS_FIRST
    while day <= RS_LAST:
        g = day_rows.get(day, pd.DataFrame(columns=KEEP))
        n += write(g[KEEP], os.path.join("rs_daily", "%s.parquet" % day), a.force, quiet=True)
        day += dt.timedelta(days=1)
    print("wrote rs_daily/: %d of %d days (the rest already existed)" % (n, (RS_LAST - RS_FIRST).days + 1))


if __name__ == "__main__":
    main()
