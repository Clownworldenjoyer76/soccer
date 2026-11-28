#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import traceback
import pandas as pd

DIRTY_SCORES_ROOT = Path("docs/win/soccer/05_final_scores/results/final_scores_dirty")
GAMES_DIR = Path("docs/win/soccer/00_intake/games")
OUTPUT_ROOT = Path("docs/win/soccer/05_final_scores/results/final_scores")

ERROR_DIR = Path("docs/win/soccer/05_final_scores/errors")
ERROR_DIR.mkdir(parents=True, exist_ok=True)

ERROR_LOG = ERROR_DIR / "01_soccer_add_game_id_errors.txt"
SUMMARY_LOG = ERROR_DIR / "01_soccer_add_game_id_summary.txt"

FINAL_SCORES_REQUIRED = [
    "sport","league","match_date","match_time",
    "home_team","away_team","home_score","away_score",
]

GAMES_REQUIRED = [
    "game_id","sport","league","match_date",
    "match_time","home_team","away_team",
]

OUTPUT_COLUMNS = [
    "sport","league","game_id","game_date","match_time",
    "home_team","away_team","home_score","away_score",
]

# noinspection DuplicatedCode
def reset_logs():
    ERROR_LOG.write_text("", encoding="utf-8")
    SUMMARY_LOG.write_text("", encoding="utf-8")

# noinspection DuplicatedCode
def log_error(msg):
    with open(ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().isoformat()}] {msg}\n")

# noinspection DuplicatedCode
def log_summary(msg):
    with open(SUMMARY_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().isoformat()}] {msg}\n")

# noinspection DuplicatedCode
def safe_read_csv(path):
    try:
        if not path.exists():
            log_error(f"MISSING FILE | {path}")
            return pd.DataFrame()
        df = pd.read_csv(path)
        if df.empty:
            log_error(f"EMPTY FILE | {path}")
            return pd.DataFrame()
        return df
    except Exception as e:
        log_error(f"READ ERROR | {path} | {e}")
        log_error(traceback.format_exc())
        return pd.DataFrame()

def validate_headers(df, required, path):
    missing = [c for c in required if c not in df.columns]
    if missing:
        log_error(f"MISSING HEADERS | {path}")
        log_error(f"Missing: {missing}")
        log_error(f"Available: {list(df.columns)}")
        return False
    return True

def extract_date_from_dirty_score_file(path):
    league = path.parent.name
    suffix = f"_{league}"
    stem = path.stem
    if stem.endswith(suffix):
        return stem[:-len(suffix)]
    return stem[:10]

def games_file_for_date(date_str):
    return GAMES_DIR / f"{date_str}_soccer_games.csv"

def normalize_key_columns(df):
    df = df.copy()
    for col in ["league","match_date","home_team","away_team"]:
        df[col] = df[col].astype(str).str.strip()
    df["league_key"] = df["league"].str.lower().str.strip()
    df["match_date_key"] = df["match_date"].str.strip()
    df["home_team_key"] = df["home_team"].str.lower().str.strip()
    df["away_team_key"] = df["away_team"].str.lower().str.strip()
    return df

def build_game_id_map(games_file):
    games_df = safe_read_csv(games_file)
    if games_df.empty:
        return pd.DataFrame()
    if not validate_headers(games_df, GAMES_REQUIRED, games_file):
        return pd.DataFrame()

    games_df = normalize_key_columns(games_df)
    game_id_map = games_df[
        ["league_key","match_date_key","home_team_key","away_team_key","game_id"]
    ].drop_duplicates()

    conflicts = (
        game_id_map
        .groupby(
            ["league_key","match_date_key","home_team_key","away_team_key"],
            dropna=False,
        )["game_id"]
        .nunique()
        .reset_index(name="game_id_count")
    )
    conflicts = conflicts[conflicts["game_id_count"] > 1]

    if not conflicts.empty:
        log_error(f"GAME_ID CONFLICTS | {games_file}")
        log_error(conflicts.to_string(index=False))
        return pd.DataFrame()

    game_id_map = game_id_map.drop_duplicates(
        subset=["league_key","match_date_key","home_team_key","away_team_key"]
    )
    log_summary(f"GAME_ID MAP | {games_file.name} | unique_games={len(game_id_map)}")
    return game_id_map

def load_neighbor_games(date_str):
    """Games files for the day before, the day of, and the day after date_str."""
    base = datetime.strptime(date_str, "%Y_%m_%d")
    frames = []
    for offset in (-1, 0, 1):
        day = (base + timedelta(days=offset)).strftime("%Y_%m_%d")
        path = games_file_for_date(day)
        if not path.exists():
            continue
        games_df = safe_read_csv(path)
        if games_df.empty or not validate_headers(games_df, GAMES_REQUIRED, path):
            continue
        frames.append(normalize_key_columns(games_df))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)

def apply_espn_fallback(merged, date_str, score_file):
    """
    ESPN (the games master) is the authority for date and home/away.
    For score rows with no exact match, look for the same league and the same
    two teams (either order) within one day. Accept only one unambiguous game.
    Matched rows take ESPN's date, home team and away team; scores are swapped
    when the score row had the teams the other way round.
    """
    missing_index = merged.index[merged["game_id"].isna()]
    if len(missing_index) == 0:
        return merged

    neighbors = load_neighbor_games(date_str)
    if neighbors.empty:
        return merged

    base = datetime.strptime(date_str, "%Y_%m_%d")
    neighbors = neighbors.copy()
    neighbors["day_offset"] = neighbors["match_date_key"].map(
        lambda value: abs((datetime.strptime(value, "%Y_%m_%d") - base).days)
    )

    for idx in missing_index:
        row = merged.loc[idx]
        pair = {row["home_team_key"], row["away_team_key"]}
        same_league = neighbors[neighbors["league_key"] == row["league_key"]]
        candidates = same_league[
            same_league.apply(
                lambda g: {g["home_team_key"], g["away_team_key"]} == pair,
                axis=1,
            )
        ]
        if candidates.empty:
            continue

        closest = candidates[candidates["day_offset"] == candidates["day_offset"].min()]
        if closest["game_id"].nunique() != 1:
            log_error(
                f"AMBIGUOUS GAME_ID MATCH | {score_file} | {row['league']} "
                f"{row['match_date']} {row['home_team']} v {row['away_team']} | "
                f"game_ids={sorted(closest['game_id'].astype(str).unique())}"
            )
            continue

        game = closest.iloc[0]
        reversed_order = row["home_team_key"] != game["home_team_key"]
        if reversed_order:
            home_score, away_score = row["away_score"], row["home_score"]
        else:
            home_score, away_score = row["home_score"], row["away_score"]

        log_summary(
            f"FALLBACK MATCH | {score_file.name} | game_id={game['game_id']} | "
            f"score_row={row['match_date']} {row['home_team']} v {row['away_team']} | "
            f"espn_row={game['match_date']} {game['home_team']} v {game['away_team']} | "
            f"reversed={reversed_order}"
        )

        merged.loc[idx, "game_id"] = game["game_id"]
        merged.loc[idx, "match_date"] = game["match_date"]
        merged.loc[idx, "home_team"] = game["home_team"]
        merged.loc[idx, "away_team"] = game["away_team"]
        merged.loc[idx, "home_score"] = home_score
        merged.loc[idx, "away_score"] = away_score

    return merged

def add_game_id_to_score_file(score_file):
    league = score_file.parent.name
    date_str = extract_date_from_dirty_score_file(score_file)
    games_file = games_file_for_date(date_str)

    log_summary(f"PROCESSING | score_file={score_file} | games_file={games_file}")

    scores_df = safe_read_csv(score_file)
    if scores_df.empty:
        return pd.DataFrame()
    if not validate_headers(scores_df, FINAL_SCORES_REQUIRED, score_file):
        return pd.DataFrame()

    game_id_map = build_game_id_map(games_file)
    if game_id_map.empty:
        log_error(f"NO GAME_ID MAP AVAILABLE | score_file={score_file}")
        return pd.DataFrame()

    scores_df = normalize_key_columns(scores_df)

    merged = scores_df.merge(
        game_id_map,
        on=["league_key","match_date_key","home_team_key","away_team_key"],
        how="left",
    )

    merged = apply_espn_fallback(merged, date_str, score_file)

    missing = merged["game_id"].isna().sum()
    attached = len(merged) - missing
    log_summary(
        f"MATCH RESULT | {score_file.name} | rows={len(merged)} "
        f"attached={attached} missing={missing}"
    )

    if missing:
        missing_rows = merged[merged["game_id"].isna()][
            ["league","match_date","home_team","away_team"]
        ].drop_duplicates()
        log_error(f"MISSING GAME_ID | {score_file}")
        log_error(missing_rows.to_string(index=False))

    merged["game_date"] = merged["match_date"]
    output_df = merged[OUTPUT_COLUMNS].copy()

    output_dir = OUTPUT_ROOT / league
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / score_file.name
    output_df.to_csv(output_file, index=False)
    log_summary(f"WROTE | {output_file}")
    return output_df

def process():
    score_files = sorted(DIRTY_SCORES_ROOT.glob("*/*.csv"))
    log_summary(f"Dirty final score files found: {len(score_files)}")

    if not score_files:
        log_error(f"NO DIRTY FINAL SCORE FILES FOUND | {DIRTY_SCORES_ROOT}")
        return

    written = 0
    for score_file in score_files:
        result = add_game_id_to_score_file(score_file)
        if not result.empty:
            written += 1

    log_summary(f"FILES WRITTEN: {written}")

def main():
    reset_logs()
    log_summary(f"=== START soccer_add_game_id.py {datetime.now().isoformat()} ===")
    process()
    log_summary(f"=== END soccer_add_game_id.py {datetime.now().isoformat()} ===")
    print("Soccer game_id attachment complete.")

if __name__ == "__main__":
    main()
