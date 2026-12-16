#!/usr/bin/env python3
# docs/win/soccer/scripts/05_final_scores/04_soccer_model_grade.py

from __future__ import annotations

import math
import traceback
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]

import pandas as pd

RAW_DIR = (REPO_ROOT / "docs/win/soccer/01_merge")
PRED_DIR = (REPO_ROOT / "docs/win/soccer/00_intake/predictions/normalized")
BOOK_DIR = (REPO_ROOT / "docs/win/soccer/00_intake/sportsbook/normalized")
ENGINE_DIR = (REPO_ROOT / "docs/win/soccer/02_juice")
SCORES_DIR = (REPO_ROOT / "docs/win/soccer/05_final_scores/results/final_scores")
OUT_DIR = (REPO_ROOT / "docs/win/soccer/05_final_scores/model_evaluation")
ERR_DIR = (REPO_ROOT / "docs/win/soccer/05_final_scores/errors")

OUT_DIR.mkdir(parents=True, exist_ok=True)
ERR_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = OUT_DIR / "SOCCER_model_results.csv"
ERROR_LOG = ERR_DIR / "soccer_model_grade_errors.txt"
SUMMARY_LOG = ERR_DIR / "soccer_model_grade_summary.txt"

RAW_REQUIRED = [
    "game_id",
    "sport",
    "league",
    "match_date",
    "match_time",
    "home_team",
    "away_team",
    "home_prob",
    "draw_prob",
    "away_prob",
    "home_xg",
    "away_xg",
    "expected_total_goals",
]

ENGINE_REQUIRED = [
    "game_id",
    "engine_home_prob",
    "engine_draw_prob",
    "engine_away_prob",
    "engine_lambda_home",
    "engine_lambda_away",
]

SCORE_REQUIRED = [
    "sport",
    "league",
    "game_id",
    "game_date",
    "match_time",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
]

PROB_SUM_TOLERANCE = 0.001
LOG_EPSILON = 1e-15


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


def read_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists():
            log_error(f"MISSING FILE | {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)

        if df.empty:
            log_error(f"EMPTY FILE | {path}")

        return df

    except Exception as e:
        log_error(f"READ ERROR | {path} | {e}")
        return pd.DataFrame()


def valid_headers(df, required, path):
    missing = [c for c in required if c not in df.columns]

    if missing:
        log_error(f"MISSING HEADERS | {path} | missing={missing}")
        return False

    return True


def game_id(value):
    if pd.isna(value):
        return ""

    s = str(value).strip()

    if s.lower() in {"", "nan", "none", "<na>"}:
        return ""

    return s[:-2] if s.endswith(".0") else s


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def validate_probs(h, d, a):
    probs = [number(h), number(d), number(a)]

    if any(v is None for v in probs):
        return False, "non_numeric_or_non_finite"

    if any(v < 0 or v > 1 for v in probs):
        return False, "outside_0_1"

    total = round(sum(probs), 6)

    if abs(round(total - 1.0, 6)) > PROB_SUM_TOLERANCE:
        return False, f"sum={total:.12f}"

    return True, "valid"


def result_from_score(home, away):
    if home > away:
        return "home"

    if away > home:
        return "away"

    return "draw"


def one_hot(result):
    return (
        1.0 if result == "home" else 0.0,
        1.0 if result == "draw" else 0.0,
        1.0 if result == "away" else 0.0,
    )


def probability_metrics(h, d, a, result):
    probs = [h, d, a]
    actual = list(one_hot(result))

    brier = sum(
        (p - y) ** 2
        for p, y in zip(probs, actual)
    )

    idx = {
        "home": 0,
        "draw": 1,
        "away": 2,
    }[result]

    log_loss = -math.log(
        max(
            min(probs[idx], 1.0),
            LOG_EPSILON,
        )
    )

    rps = (
        (probs[0] - actual[0]) ** 2
        + (
            (probs[0] + probs[1])
            - (actual[0] + actual[1])
        ) ** 2
    ) / 2.0

    return brier, log_loss, rps


def clean_text(value):
    return "" if pd.isna(value) else str(value).strip()


def fixture_key(row, date_field="match_date"):
    return tuple(clean_text(row.get(field, "")).casefold() for field in
                 ("league", date_field, "home_team", "away_team"))


def build_score_index():
    idx = {}
    ids = {}
    files = rows = 0
    for path in sorted(SCORES_DIR.glob("*/*.csv")):
        df = read_csv(path)
        if df.empty:
            continue
        if not valid_headers(df, SCORE_REQUIRED, path):
            raise ValueError(f"Invalid final score schema: {path}")
        files += 1
        for _, r in df.iterrows():
            rows += 1
            gid = game_id(r.get("game_id"))
            key = fixture_key(r, "game_date")
            hs, aws = number(r.get("home_score")), number(r.get("away_score"))
            if not all(key) or any(v is None or v < 0 or not v.is_integer() for v in (hs, aws)):
                log_error(f"INVALID FINAL SCORE | {path} | {key}")
                continue
            if key[1] != path.name[:10]:
                raise ValueError(f"Off-date final score: {path} | {key}")
            score = {"score_game_id": gid,
                     "score_game_date": clean_text(r.get("game_date")),
                     "score_match_time": clean_text(r.get("match_time")),
                     "score_home_team": clean_text(r.get("home_team")),
                     "score_away_team": clean_text(r.get("away_team")),
                     "home_score": hs, "away_score": aws}
            if key in idx:
                raise ValueError(f"Duplicate final-score fixture: {key}")
            if gid:
                if gid in ids and ids[gid] != key:
                    raise ValueError(f"Final-score ID collision: {gid} | {ids[gid]} | {key}")
                ids[gid] = key
            idx[key] = score
    log_summary(f"FINAL SCORES INDEXED | files={files} rows={rows} valid_games={len(idx)}")
    return idx


def build_engine_index(path):
    if not path.exists():
        return {}
    df = read_csv(path)
    if df.empty:
        return {}
    if not valid_headers(df, ENGINE_REQUIRED + ["league", "match_date", "home_team", "away_team"], path):
        raise ValueError(f"Invalid engine schema: {path}")
    idx = {}
    for _, r in df.iterrows():
        gid = game_id(r.get("game_id"))
        key = fixture_key(r)
        if not gid or not all(key):
            continue
        if key in idx:
            raise ValueError(f"Duplicate engine fixture: {path} | {key}")
        idx[key] = r.to_dict()
    return idx


def slate_rows(path, required):
    if not path.exists():
        return {}
    df = read_csv(path)
    if df.empty:
        return {}
    if not valid_headers(df, required, path):
        raise ValueError(f"Invalid input schema: {path}")
    result = {}
    for _, row in df.iterrows():
        key = fixture_key(row)
        if not all(key) or key[1] != path.name[:10]:
            log_error(f"OFF-DATE OR INVALID FIXTURE | {path} | {key}")
            continue
        if key in result:
            raise ValueError(f"Duplicate fixture: {path} | {key}")
        result[key] = row.to_dict()
    return result


def process():
    scores = build_score_index()

    if not PRED_DIR.is_dir() or not BOOK_DIR.is_dir():
        raise FileNotFoundError("Normalized prediction and sportsbook directories are required")
    stems = sorted({p.stem for p in PRED_DIR.glob("*.csv")} |
                   {p.stem for p in BOOK_DIR.glob("*.csv")})
    out = []
    missing_score_rows = []
    missing_id_rows = []
    seen = set()
    counts = {"raw_rows": 0, "known_scores": 0, "no_score": 0,
              "raw_invalid": 0, "raw_unavailable_ml_only": 0, "engine_missing": 0, "engine_invalid": 0,
              "normalized_prediction_rows": 0, "predictions_graded": 0,
              "predictions_graded_without_odds": 0, "blank_id_exact_score_matches": 0,
              "ml_only_rows": 0, "identity_conflicts": 0}
    for stem in stems:
        pred_path = PRED_DIR / f"{stem}.csv"
        raw_path = RAW_DIR / f"{stem}_match_odds.csv"
        preds = slate_rows(pred_path, RAW_REQUIRED)
        books = slate_rows(BOOK_DIR / f"{stem}.csv", RAW_REQUIRED[:7])
        # Keep ML-only rows from the current merged sportsbook slate, but never
        # let a stale merge row replace or duplicate a normalized prediction.
        merged = slate_rows(raw_path, RAW_REQUIRED)
        raw = dict(preds)
        for key, row in merged.items():
            if key not in books or key in raw:
                continue
            if game_id(row.get("game_id")) != game_id(books[key].get("game_id")):
                raise ValueError(f"Merged sportsbook ID conflict: {key}")
            # A stale raw prediction absent from normalized predictions must not
            # be evaluated. ML-only rows intentionally have blank raw forecasts.
            if any(number(row.get(f)) is not None for f in ("home_prob", "draw_prob", "away_prob")):
                log_error(f"STALE MERGED PREDICTION EXCLUDED | {key}")
                continue
            raw[key] = row
        engine_idx = build_engine_index(ENGINE_DIR / raw_path.name)
        for key, r in raw.items():
            counts["raw_rows"] += 1
            is_prediction = key in preds
            if is_prediction:
                counts["normalized_prediction_rows"] += 1
            else:
                counts["ml_only_rows"] += 1
            if key in seen:
                raise ValueError(f"Duplicate evaluation fixture: {key}")
            seen.add(key)
            score = scores.get(key)
            if score is None:
                counts["no_score"] += 1
                missing_score_rows.append(dict(zip(("league", "match_date", "home_team", "away_team"), key), game_id=game_id(r.get("game_id")), source="normalized_prediction" if is_prediction else "ml_only", reason="no_exact_final_score"))
                continue
            league = key[0]
            gid = game_id(r.get("game_id"))
            score_gid = score["score_game_id"]
            if gid and score_gid and gid != score_gid:
                counts["identity_conflicts"] += 1
                log_error(f"PREDICTION/SCORE ID CONFLICT | {key} | {gid} != {score_gid}")
                continue
            if not gid or not score_gid:
                counts["blank_id_exact_score_matches"] += 1
                missing_id_rows.append(dict(zip(("league", "match_date", "home_team", "away_team"), key), prediction_game_id=gid, score_game_id=score_gid, resolved_game_id=gid or score_gid, source="normalized_prediction" if is_prediction else "ml_only"))
            # Use an existing verified ID only; exact fixture matches may be
            # graded without an ID when neither side has one.
            gid = gid or score_gid
            counts["known_scores"] += 1
            if is_prediction:
                counts["predictions_graded"] += 1
                if key not in books:
                    counts["predictions_graded_without_odds"] += 1

            hs = score["home_score"]
            aws = score["away_score"]

            actual_result = (
                result_from_score(
                    hs,
                    aws,
                )
            )

            (
                actual_home,
                actual_draw,
                actual_away,
            ) = one_hot(
                actual_result
            )

            rh = number(
                r.get("home_prob")
            )

            rd = number(
                r.get("draw_prob")
            )

            ra = number(
                r.get("away_prob")
            )

            raw_valid, raw_status = (
                validate_probs(
                    rh,
                    rd,
                    ra,
                )
            )

            if raw_valid:
                (
                    raw_brier,
                    raw_log_loss,
                    raw_rps,
                ) = probability_metrics(
                    rh,
                    rd,
                    ra,
                    actual_result,
                )

            else:
                raw_brier = None
                raw_log_loss = None
                raw_rps = None
                if not is_prediction and all(pd.isna(r.get(f)) or str(r.get(f)).strip() == "" for f in ("home_prob", "draw_prob", "away_prob")):
                    counts["raw_unavailable_ml_only"] += 1
                    raw_status = "unavailable_ml_only"
                else:
                    counts["raw_invalid"] += 1
                    log_error(f"INVALID RAW PROBABILITIES | league={league} game_id={gid} | {raw_status}")

            e = engine_idx.get(key) if key in books else None
            if e is not None and (not gid or game_id(e.get("game_id")) != gid
                                  or game_id(books[key].get("game_id")) != gid):
                log_error(f"ENGINE ID CONFLICT | {key}")
                counts["identity_conflicts"] += 1
                e = None

            if e is None:
                counts[
                    "engine_missing"
                ] += 1

                eh = None
                ed = None
                ea = None
                elh = None
                ela = None

                engine_valid = False
                engine_status = (
                    "missing_engine_row"
                )

                engine_brier = None
                engine_log_loss = None
                engine_rps = None

            else:
                eh = number(
                    e.get(
                        "engine_home_prob"
                    )
                )

                ed = number(
                    e.get(
                        "engine_draw_prob"
                    )
                )

                ea = number(
                    e.get(
                        "engine_away_prob"
                    )
                )

                elh = number(
                    e.get(
                        "engine_lambda_home"
                    )
                )

                ela = number(
                    e.get(
                        "engine_lambda_away"
                    )
                )

                (
                    engine_valid,
                    engine_status,
                ) = validate_probs(
                    eh,
                    ed,
                    ea,
                )

                if engine_valid:
                    (
                        engine_brier,
                        engine_log_loss,
                        engine_rps,
                    ) = probability_metrics(
                        eh,
                        ed,
                        ea,
                        actual_result,
                    )

                else:
                    counts[
                        "engine_invalid"
                    ] += 1

                    engine_brier = None
                    engine_log_loss = None
                    engine_rps = None

                    log_error(
                        f"INVALID ENGINE PROBABILITIES | "
                        f"league={league} "
                        f"game_id={gid} | "
                        f"{engine_status}"
                    )

            hxg = number(
                r.get("home_xg")
            )

            axg = number(
                r.get("away_xg")
            )

            txg = number(
                r.get(
                    "expected_total_goals"
                )
            )

            actual_total = hs + aws
            ph, pa = number(r.get("proj_home")), number(r.get("proj_away"))
            pt = number(r.get("projected_total_goals"))
            phe = ph - hs if ph is not None else None
            pae = pa - aws if pa is not None else None
            pte = pt - actual_total if pt is not None else None

            he = (
                hxg - hs
                if hxg is not None
                else None
            )

            ae = (
                axg - aws
                if axg is not None
                else None
            )

            te = (
                txg - actual_total
                if txg is not None
                else None
            )

            out.append(
                {
                    "game_id": gid,
                    "sport": str(
                        r.get(
                            "sport",
                            "",
                        )
                    ).strip(),
                    "league": league,
                    "match_date": str(
                        r.get(
                            "match_date",
                            "",
                        )
                    ).strip(),
                    "match_time": str(
                        r.get(
                            "match_time",
                            "",
                        )
                    ).strip(),
                    "home_team": str(
                        r.get(
                            "home_team",
                            "",
                        )
                    ).strip(),
                    "away_team": str(
                        r.get(
                            "away_team",
                            "",
                        )
                    ).strip(),
                    **score,
                    "actual_total_goals": actual_total,
                    "actual_result": actual_result,
                    "actual_home": actual_home,
                    "actual_draw": actual_draw,
                    "actual_away": actual_away,
                    "raw_home_prob": rh,
                    "raw_draw_prob": rd,
                    "raw_away_prob": ra,
                    "raw_probs_valid": raw_valid,
                    "raw_probs_status": raw_status,
                    "raw_brier": raw_brier,
                    "raw_log_loss": raw_log_loss,
                    "raw_rps": raw_rps,
                    "engine_home_prob": eh,
                    "engine_draw_prob": ed,
                    "engine_away_prob": ea,
                    "engine_probs_valid": engine_valid,
                    "engine_probs_status": engine_status,
                    "engine_brier": engine_brier,
                    "engine_log_loss": engine_log_loss,
                    "engine_rps": engine_rps,
                    "prediction_source": "normalized_prediction" if is_prediction else "ml_only_merge",
                    "odds_available": key in books,
                    "goal_forecast_source": clean_text(r.get("goal_forecast_source", "")),
                    "proj_home": ph,
                    "proj_away": pa,
                    "projected_total_goals": pt,
                    **{f"{name}_{metric}": val for name, error in
                       (("proj_home", phe), ("proj_away", pae), ("projected_total_goals", pte))
                       for metric, val in (("error", error),
                           ("abs_error", abs(error) if error is not None else None),
                           ("squared_error", error**2 if error is not None else None))},
                    "home_xg": hxg,
                    "away_xg": axg,
                    "expected_total_goals": txg,
                    "engine_lambda_home": elh,
                    "engine_lambda_away": ela,
                    "home_xg_error": he,
                    "home_xg_abs_error": (
                        abs(he)
                        if he is not None
                        else None
                    ),
                    "home_xg_squared_error": (
                        he ** 2
                        if he is not None
                        else None
                    ),
                    "away_xg_error": ae,
                    "away_xg_abs_error": (
                        abs(ae)
                        if ae is not None
                        else None
                    ),
                    "away_xg_squared_error": (
                        ae ** 2
                        if ae is not None
                        else None
                    ),
                    "total_xg_error": te,
                    "total_xg_abs_error": (
                        abs(te)
                        if te is not None
                        else None
                    ),
                    "total_xg_squared_error": (
                        te ** 2
                        if te is not None
                        else None
                    ),
                }
            )

    if counts["identity_conflicts"]:
        raise ValueError(f"Evaluation identity conflicts: {counts['identity_conflicts']}; see {ERROR_LOG}")
    pd.DataFrame(missing_score_rows, columns=["league", "match_date", "home_team", "away_team", "game_id", "source", "reason"]).to_csv(OUT_DIR / "SOCCER_missing_final_scores.csv", index=False)
    pd.DataFrame(missing_id_rows, columns=["league", "match_date", "home_team", "away_team", "prediction_game_id", "score_game_id", "resolved_game_id", "source"]).to_csv(OUT_DIR / "SOCCER_missing_game_ids.csv", index=False)
    log_summary(f"AUDIT | missing_scores={len(missing_score_rows)} | missing_id_matches={len(missing_id_rows)}")
    if not out:
        if MASTER_FILE.exists():
            MASTER_FILE.unlink()

        log_error(
            "NO MODEL EVALUATION ROWS "
            "WITH KNOWN FINAL SCORES"
        )
        return

    result = (
        pd.DataFrame(out)
        .sort_values(
            [
                "match_date",
                "league",
                "game_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    result.to_csv(
        MASTER_FILE,
        index=False,
    )

    log_summary(
        f"MODEL MASTER WRITTEN | "
        f"rows={len(result)} | "
        f"{MASTER_FILE}"
    )

    log_summary(
        "ACCOUNTING | "
        + " | ".join(
            f"{k}={v}"
            for k, v
            in counts.items()
        )
    )


def main():
    reset_logs()

    log_summary(
        f"=== START "
        f"04_soccer_model_grade.py "
        f"{datetime.now().isoformat()} ==="
    )

    try:
        process()

        log_summary(
            f"=== END "
            f"04_soccer_model_grade.py "
            f"{datetime.now().isoformat()} ==="
        )

        print(
            "Soccer model grading complete."
        )

    except Exception as e:
        log_error(
            f"FATAL | {e}\n"
            f"{traceback.format_exc()}"
        )
        raise


if __name__ == "__main__":
    main()