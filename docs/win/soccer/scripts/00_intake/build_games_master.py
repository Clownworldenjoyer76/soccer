#!/usr/bin/env python3

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path

import sys as _incremental_sys
_incremental_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _incremental as inc


SPORTSBOOK_ROOT = Path("docs/win/soccer/00_intake/sportsbook")
OUTPUT_DIR = Path("docs/win/soccer/00_intake/games")
FINAL_SCORES_ROOT = Path("docs/win/soccer/05_final_scores/results/final_scores")
TEAM_MAP = Path("docs/win/soccer/mappings/team_map_soccer.csv")

FIELDS = [
    "game_id",
    "sport",
    "league",
    "match_date",
    "match_time",
    "home_team",
    "away_team",
]

DATE_RE = re.compile(r"^(\d{4}_\d{2}_\d{2})_")

LEAGUE_MAP = {
    "la liga": "laliga",
    "la_liga": "laliga",
    "laliga": "laliga",
    "epl": "epl",
    "serie a": "seriea",
    "serie_a": "seriea",
    "seriea": "seriea",
    "bundesliga": "bundesliga",
    "ligue 1": "ligue1",
    "ligue_1": "ligue1",
    "ligue1": "ligue1",
    "mls": "mls",
}


def clean(value) -> str:
    return str(value or "").strip()


def normalize_league(value: str) -> str:
    value = clean(value).lower()
    return LEAGUE_MAP.get(value, value)


def source_date(path: Path) -> str:
    match = DATE_RE.match(path.name)
    return match.group(1) if match else ""


def clean_id(value) -> str:
    value = clean(value)
    if value.lower() in ("nan", "none"):
        return ""
    return re.sub(r"\.0+$", "", value)


def load_team_map():
    mapping = {}
    if TEAM_MAP.exists():
        with TEAM_MAP.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                key = (normalize_league(row["league"]), clean(row["alias"]).casefold())
                value = clean(row["canonical_team"])
                if not value or (key in mapping and mapping[key] != value):
                    raise ValueError(f"Conflicting team map entry: {key}")
                mapping[key] = value
    return mapping


def row_from(raw, date_field="match_date", mapping=None):
    row = {field: clean(raw.get(field)) for field in FIELDS}
    row["sport"] = row["sport"].lower()
    row["league"] = normalize_league(row["league"])
    row["game_id"] = clean_id(row["game_id"])
    row["match_date"] = clean(raw.get(date_field))
    if mapping:
        for field in ("home_team", "away_team"):
            row[field] = mapping.get((row["league"], row[field].casefold()), row[field])
    return row


def source_files() -> list[Path]:
    files: list[Path] = []

    for path in sorted(SPORTSBOOK_ROOT.glob("*/*.csv")):
        if path.parent.name.lower() == "normalized":
            continue

        if not path.name.endswith("_soccer.csv"):
            continue

        if not source_date(path):
            continue

        files.append(path)

    return files


def fixture_key(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row["sport"].casefold(),
        row["league"].casefold(),
        row["match_date"],
        row["home_team"].casefold(),
        row["away_team"].casefold(),
    )


def validate_row(row: dict[str, str], path: Path) -> None:
    required = [
        "game_id",
        "sport",
        "league",
        "match_date",
        "home_team",
        "away_team",
    ]

    missing = [field for field in required if not row[field]]

    if missing:
        raise ValueError(
            f"{path} contains fixture with missing required values "
            f"{missing}: {row}"
        )
    if not row["game_id"].isdigit():
        raise ValueError(f"Invalid game ID in {path}: {row}")
    if row["sport"] != "soccer" or row["league"] not in set(LEAGUE_MAP.values()):
        raise ValueError(f"Invalid sport or league in {path}: {row}")
    datetime.strptime(row["match_date"], "%Y_%m_%d")
    if row["home_team"].casefold() == row["away_team"].casefold():
        raise ValueError(f"Identical home/away teams in {path}: {row}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    by_date: dict[
        str,
        dict[
            tuple[str, str, str, str, str],
            dict[str, str],
        ],
    ] = {}

    mapping = load_team_map()
    source_files_read = 0
    source_rows_read = 0
    off_date_rows_skipped = 0
    duplicate_fixture_rows_removed = 0
    duplicate_fixture_id_changes = 0

    for path in source_files():
        file_date = source_date(path)

        with path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as handle:
            reader = csv.DictReader(handle)

            headers = set(reader.fieldnames or [])
            missing_headers = set(FIELDS) - headers

            if missing_headers:
                raise ValueError(
                    f"{path} missing required columns: "
                    f"{sorted(missing_headers)}"
                )

            source_files_read += 1

            for raw in reader:
                source_rows_read += 1

                row = {
                    "game_id": clean(raw.get("game_id")),
                    "sport": clean(raw.get("sport")).lower(),
                    "league": normalize_league(raw.get("league")),
                    "match_date": clean(raw.get("match_date")),
                    "match_time": clean(raw.get("match_time")),
                    "home_team": clean(raw.get("home_team")),
                    "away_team": clean(raw.get("away_team")),
                }

                validate_row(row, path)

                # A sportsbook file is authoritative only for the date in
                # its filename. Historical sportsbook files can retain
                # fixtures that later moved to another date. Those stale
                # rows must not be imported into the destination date's
                # master fixture file.
                if row["match_date"] != file_date:
                    off_date_rows_skipped += 1
                    continue

                date_rows = by_date.setdefault(file_date, {})
                key = fixture_key(row)

                existing = date_rows.get(key)

                if existing is None:
                    date_rows[key] = row
                    continue

                duplicate_fixture_rows_removed += 1

                if existing["game_id"] != row["game_id"]:
                    duplicate_fixture_id_changes += 1

                    print(
                        "WARNING duplicate fixture with multiple game_ids; "
                        "keeping first authoritative row from date file | "
                        f"date={file_date} "
                        f"league={row['league']} "
                        f"home={row['home_team']} "
                        f"away={row['away_team']} "
                        f"kept={existing['game_id']} "
                        f"ignored={row['game_id']}"
                    )

    # Final-score-only fixtures must survive every rebuild. Final scores are an
    # independent completed-game source; never invent odds or IDs for blank-ID rows.
    score_only_added = 0
    score_odds_matches = 0
    score_blank_ids = 0
    score_files_read = 0
    prior_master_only = 0
    if not FINAL_SCORES_ROOT.is_dir():
        raise FileNotFoundError(f"Missing final scores directory: {FINAL_SCORES_ROOT}")
    score_ids = {}
    for path in sorted(FINAL_SCORES_ROOT.glob("*/*.csv")):
        file_date = source_date(path)
        if not file_date or not path.stem.endswith(f"_{path.parent.name}"):
            continue
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = (set(FIELDS) - {"match_date"}) | {"game_date", "home_score", "away_score"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"Missing final score columns in {path}: {sorted(required-set(reader.fieldnames or []))}")
            score_files_read += 1
            for raw in reader:
                row = row_from(raw, "game_date", mapping)
                if row["match_date"] != file_date or row["league"] != normalize_league(path.parent.name):
                    raise ValueError(f"Off-date or wrong-league final score in {path}: {row}")
                if not all(re.fullmatch(r"[0-9]+(?:\.0+)?", clean(raw.get(f))) for f in ("home_score", "away_score")):
                    raise ValueError(f"Invalid completed score in {path}: {raw}")
                if not row["game_id"]:
                    score_blank_ids += 1
                    continue
                validate_row(row, path)
                key = fixture_key(row)
                existing = by_date.setdefault(file_date, {}).get(key)
                if key in score_ids and score_ids[key] != row["game_id"]:
                    raise ValueError(f"Conflicting final score IDs for {key}: {score_ids[key]} vs {row['game_id']}")
                score_ids[key] = row["game_id"]
                if existing is not None:
                    if existing["game_id"] != row["game_id"]:
                        raise ValueError(f"Odds/final ID disagreement for {key}: {existing['game_id']} vs {row['game_id']}")
                    if not existing["match_time"]:
                        existing["match_time"] = row["match_time"]
                    score_odds_matches += 1
                else:
                    by_date[file_date][key] = row
                    score_only_added += 1

    # The import also preserved existing master-only fixtures. Retain those
    # exact identities, but never use them to override odds or completed scores.
    # A conflicting ID is a fatal preflight error, not an automatic date change.
    for path in sorted(OUTPUT_DIR.glob("*_soccer_games.csv")):
        file_date = source_date(path)
        if not file_date:
            continue
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not set(FIELDS) <= set(reader.fieldnames or []):
                raise ValueError(f"Existing master missing columns: {path}")
            for raw in reader:
                row = row_from(raw, mapping=mapping)
                validate_row(row, path)
                if row["match_date"] != file_date:
                    raise ValueError(f"Off-date existing master row in {path}: {row}")
                key = fixture_key(row)
                existing = by_date.setdefault(file_date, {}).get(key)
                if existing is None:
                    by_date[file_date][key] = row
                    prior_master_only += 1
                elif existing["game_id"] != row["game_id"]:
                    raise ValueError(f"Existing master ID disagreement for {key}: {existing['game_id']} vs {row['game_id']}")
                elif not existing["match_time"]:
                    existing["match_time"] = row["match_time"]

    # Supplement the master only. Never create prices or replace another source's ID.
    espn_added = 0
    fixture_root = SPORTSBOOK_ROOT.parent / "espn_fixture_ids"
    for path in sorted(fixture_root.glob("*/*_fixtures.csv")):
        file_date = source_date(path)
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Invalid ESPN fixture header: {path}")
            for raw in reader:
                row = row_from(raw, mapping=mapping)
                validate_row(row, path)
                if row["match_date"] != file_date or row["league"] != normalize_league(path.parent.name):
                    raise ValueError(f"Off-date or wrong-league ESPN fixture in {path}: {row}")
                key = fixture_key(row)
                fixtures = by_date.setdefault(file_date, {})
                existing = fixtures.get(key)
                if existing is None:
                    fixtures[key] = row
                    espn_added += 1
                elif existing["game_id"] != row["game_id"]:
                    raise ValueError(f"ESPN ID conflict for {key}: {existing['game_id']} vs {row['game_id']}")
    print(f"ESPN MASTER | supplemental fixtures={espn_added}")

    # Global uniqueness, including across dates and leagues, is checked BEFORE
    # writing a single output. Earlier logic only checked each day's file.
    all_ids = {}
    for date, fixtures in sorted(by_date.items()):
        for key, row in fixtures.items():
            prior = all_ids.setdefault(row["game_id"], key)
            if prior != key:
                raise ValueError(f"Global game ID collision: {row['game_id']} | {prior} vs {key}")
    print(f"MASTER PREFLIGHT | fixtures={len(all_ids)} | final_score_only={score_only_added} | "
          f"odds_final_matches={score_odds_matches} | blank_final_ids_skipped={score_blank_ids} | "
          f"prior_master_only={prior_master_only} | final_score_files={score_files_read}")

    files_written = 0
    games_written = 0

    for match_date, fixture_rows in sorted(by_date.items()):
        rows = list(fixture_rows.values())

        rows.sort(
            key=lambda sort_row: (
                sort_row["league"],
                sort_row["match_time"],
                sort_row["home_team"],
                sort_row["away_team"],
                sort_row["game_id"],
            )
        )

        seen_fixtures: set[
            tuple[str, str, str, str, str]
        ] = set()

        seen_game_ids: dict[
            str,
            tuple[str, str, str, str, str],
        ] = {}

        for row in rows:
            key = fixture_key(row)

            if key in seen_fixtures:
                raise ValueError(
                    "Duplicate fixture survived master build: "
                    f"{row}"
                )

            seen_fixtures.add(key)

            game_id = row["game_id"]

            prior_key = seen_game_ids.get(game_id)

            if prior_key is not None and prior_key != key:
                raise ValueError(
                    f"game_id {game_id} maps to multiple fixtures "
                    f"on {match_date}: {prior_key} vs {key}"
                )

            seen_game_ids[game_id] = key

        output_path = (
            OUTPUT_DIR
            / f"{match_date}_soccer_games.csv"
        )

        written = inc.write_csv(output_path, inc.dict_csv_bytes(FIELDS, rows))
        files_written += int(written)
        games_written += len(rows)

        print(
            f"{'WROTE' if written else 'UNCHANGED'} {output_path} "
            f"({len(rows)} games)"
        )

    print(
        "Games master complete. "
        f"source_files={source_files_read} "
        f"source_rows={source_rows_read} "
        f"off_date_rows_skipped={off_date_rows_skipped} "
        f"duplicate_fixture_rows_removed="
        f"{duplicate_fixture_rows_removed} "
        f"duplicate_fixture_id_changes="
        f"{duplicate_fixture_id_changes} "
        f"files_written={files_written} "
        f"games_written={games_written}"
    )


if __name__ == "__main__":
    main()