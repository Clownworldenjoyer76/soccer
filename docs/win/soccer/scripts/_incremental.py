"""Content-based, cross-platform incremental CSV support for soccer stages."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

VERSION = 1
TOLERANCE = Decimal("1e-12")
IDENTITY = {"game_id", "sport", "league", "match_date", "game_date", "match_time",
            "home_team", "away_team", "market", "side"}
PREDICTION = {"home_prob", "draw_prob", "away_prob", "home_xg", "away_xg",
              "expected_total_goals", "proj_home", "proj_away", "projected_total_goals"}
ODDS = {"dk_home_decimal", "dk_draw_decimal", "dk_away_decimal", "dk_over25_decimal",
        "dk_under25_decimal", "dk_over35_decimal", "dk_under35_decimal", "btts_yes",
        "btts_no", "odds", "american_odds"}
MARKETS = ("match_odds", "total_25", "total_35", "btts")
LEAGUES = ("epl", "bundesliga", "laliga", "ligue1", "mls", "seriea")
MARKET_RE = re.compile(r"^\d{4}_\d{2}_\d{2}_(?:" + "|".join(LEAGUES) +
                       r")_(?:" + "|".join(MARKETS) + r")\.csv$")


def force_requested():
    return "--force" in sys.argv[1:] or os.environ.get("SOCCER_FORCE_REBUILD") == "1"


def line_normalized(data):
    # For CSV and text only; binary model artifacts are hashed separately.
    return data.replace(b"\r\n", b"\n")


def digest(path, *, binary=False):
    path = Path(path)
    if not path.is_file():
        return None
    if not binary:
        return hashlib.sha256(line_normalized(path.read_bytes())).hexdigest()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(paths):
    return [digest(path) for path in paths]


def snapshot(paths, *, base_only=False):
    return {p.name: base_digest(p) if base_only else digest(p) for p in paths}


def csv_bytes(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def dict_csv_bytes(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=header, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def frame_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def table(data, *, base_only=False):
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True))
    if not rows:
        return [], []
    header = rows[0]
    if len(set(header)) != len(header) or any(len(r) != len(header) for r in rows[1:]):
        raise ValueError("Malformed CSV header or record")
    keep = [i for i, col in enumerate(header) if not base_only or not col.startswith("ml_")]
    return [header[i] for i in keep], [[r[i] for i in keep] for r in rows[1:]]


def base_digest(path):
    if not path.is_file():
        return None
    header, rows = table(path.read_bytes(), base_only=True)
    return hashlib.sha256(csv_bytes(header, rows)).hexdigest()


def near_allowed(col, mode):
    if col in IDENTITY or col in ODDS:
        return False
    if mode == "prediction":
        return col in PREDICTION
    if mode == "ml":
        return col.startswith("ml_")
    if mode == "derived":
        return col.startswith(("ml_", "engine_", "fair_", "dc_", "adjusted_", "juiced_")) or (
            col in PREDICTION or col in {"ev", "kelly", "model_prob", "edge",
            "ev_prob", "kelly_prob", "fair_odds_prob", "fair_odds", "edge_prob",
            "edge_fair_odds", "ml_predictability", "ml_skip_prob"} or
            col.endswith(("_ev", "_kelly", "_edge", "_prob", "_fair_odds", "_fair_decimal")))
    return False


def cell_equal(a, b, col, mode):
    if a == b:
        return True
    if not a or not b or (col in IDENTITY and col != "game_id"):
        return False
    # Numeric spelling (e.g. 2.00 vs 2.0) is not a data difference; IDs,
    # prices and other non-derived numbers are never compared approximately.
    try:
        x, y = Decimal(a), Decimal(b)
        if not x.is_finite() or not y.is_finite():
            return False
        return x == y or (near_allowed(col, mode) and abs(x-y) <= TOLERANCE)
    except (InvalidOperation, ValueError):
        return False


def equivalent(old, new, *, mode="exact", base_only=False, allow_column_reorder=False):
    if line_normalized(old) == line_normalized(new):
        return True
    try:
        h1, r1 = table(old, base_only=base_only)
        h2, r2 = table(new, base_only=base_only)
        if h1 != h2:
            if not allow_column_reorder or set(h1) != set(h2):
                return False
            index = [h2.index(col) for col in h1]
            r2 = [[row[i] for i in index] for row in r2]
        return len(r1) == len(r2) and all(
            cell_equal(a, b, col, mode) for x, y in zip(r1, r2)
            for col, a, b in zip(h1, x, y)
        )
    except (UnicodeError, csv.Error, ValueError):
        return False


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".soccer-write-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_csv(path, data, *, mode="exact", base_only=False, allow_column_reorder=False):
    path = Path(path)
    if path.exists() and equivalent(path.read_bytes(), data, mode=mode,
                                    base_only=base_only,
                                    allow_column_reorder=allow_column_reorder):
        return False
    atomic_bytes(path, data)
    return True


class State:
    """A missing, changed or damaged record never authorizes a skip."""
    def __init__(self, root, stage, code_paths):
        self.path = Path(root) / ".incremental" / (stage + ".json")
        self.code = signature([Path(__file__), *code_paths])
        self.entries = {}
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if (saved.get("version") == VERSION and saved.get("code") == self.code
                        and isinstance(saved.get("entries"), dict)):
                    self.entries = saved["entries"]
            except (OSError, ValueError, AttributeError):
                print(f"INCREMENTAL | invalid state ignored: {self.path.name}")
        self.force = force_requested()

    def valid(self, key, dependencies, outputs):
        return not self.force and self.entries.get(key) == {
            "dependencies": dependencies, "outputs": outputs
        }

    def record(self, key, dependencies, outputs):
        self.entries[key] = {"dependencies": dependencies, "outputs": outputs}

    def retain(self, keys):
        self.entries = {key: value for key, value in self.entries.items() if key in keys}

    def save(self):
        data = (json.dumps({"version": VERSION, "code": self.code, "entries": self.entries},
                           sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        if not self.path.exists() or line_normalized(self.path.read_bytes()) != data:
            atomic_bytes(self.path, data)


def remove_stale_market_files(output_dir, expected):
    for path in output_dir.glob("*.csv"):
        if MARKET_RE.fullmatch(path.name) and path.name not in expected:
            path.unlink()
