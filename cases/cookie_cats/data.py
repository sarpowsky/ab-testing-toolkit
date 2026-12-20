"""Download, verify and load the Cookie Cats dataset.

Dataset
-------
Cookie Cats is a mobile puzzle game by Tactile Games.  In this public A/B test
players were assigned to one of two versions: ``gate_30`` (control: first gate
at level 30) or ``gate_40`` (treatment: gate moved to level 40).  The CSV has
90,189 rows with columns ``userid``, ``version``, ``sum_gamerounds`` (rounds
played in first 14 days), ``retention_1`` and ``retention_7`` (booleans).

Source and license
------------------
Kaggle ``yufengg/cookie-cats`` (https://www.kaggle.com/datasets/yufengg/cookie-cats),
released for educational/research use via DataCamp material.  Raw data is
gitignored and fetched by :func:`download_cookie_cats`, which verifies row
count, columns, structure and SHA-256 against ``configs/cookie_cats.yaml`` and
writes provenance to ``data/manifest.json``.

The checksum and expected group counts below identify the standard
90,189-row distribution.  Files whose content fails validation are rejected.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "cookie_cats.yaml"

EXPECTED_COLUMNS = ["userid", "version", "sum_gamerounds", "retention_1", "retention_7"]


class DataValidationError(ValueError):
    """Raised when the Cookie Cats CSV fails structural/provenance validation."""


def load_case_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the Cookie Cats YAML config."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_cookie_cats(
    df: pd.DataFrame,
    expected_rows: int | None = 90189,
    expected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Validate structure/types of a Cookie Cats dataframe and return a quality report.

    Checks
    ------
    - exact column set/order (``userid, version, sum_gamerounds, retention_1, retention_7``)
    - expected row count (90,189)
    - no missing values, no duplicate rows, unique ``userid``
    - ``version`` contains both expected arm labels
    - ``sum_gamerounds`` non-negative integer; retention columns boolean
    """
    cols = list(expected_columns or EXPECTED_COLUMNS)
    errors: list[str] = []
    if list(df.columns) != cols:
        errors.append(f"columns {list(df.columns)} != expected {cols}")
    if expected_rows is not None and len(df) != expected_rows:
        errors.append(f"row count {len(df)} != expected {expected_rows}")
    missing = int(df.isna().sum().sum())
    if missing:
        errors.append(f"found {missing} missing values")
    dup_rows = int(df.duplicated().sum())
    if dup_rows:
        errors.append(f"found {dup_rows} duplicate rows")
    if "userid" in df.columns:
        dup_ids = int(df["userid"].duplicated().sum())
        if dup_ids:
            errors.append(f"found {dup_ids} duplicate userid values")
    if "version" in df.columns:
        levels = set(df["version"].astype(str).unique())
        if not {"gate_30", "gate_40"} <= levels or levels - {"gate_30", "gate_40"}:
            errors.append(f"unexpected version levels: {sorted(levels)}")
    if "sum_gamerounds" in df.columns:
        sg = df["sum_gamerounds"]
        if not pd.api.types.is_numeric_dtype(sg):
            errors.append("sum_gamerounds is not numeric")
        elif (sg < 0).any() or (sg != sg.round()).any():
            errors.append("sum_gamerounds must be non-negative integers")
    for col in ("retention_1", "retention_7"):
        if col in df.columns and not pd.api.types.is_bool_dtype(df[col]):
            values = set(df[col].dropna().unique().tolist())
            if not values <= {True, False}:
                errors.append(f"{col} is not boolean (values: {values})")
    if errors:
        raise DataValidationError("; ".join(errors))

    group_counts = {str(k): int(v) for k, v in df["version"].value_counts().sort_index().items()}
    retention_rates = {
        col: {
            "overall_rate": float(df[col].mean()),
            "by_group": {str(k): float(v) for k, v in df.groupby("version")[col].mean().items()},
        }
        for col in ("retention_1", "retention_7")
    }
    sg = df["sum_gamerounds"].astype(int)
    return {
        "rows": int(len(df)),
        "columns": list(cols),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_values": missing,
        "duplicate_rows": dup_rows,
        "duplicate_userids": int(df["userid"].duplicated().sum()) if "userid" in df else None,
        "unique_userids": int(df["userid"].nunique()) if "userid" in df else None,
        "version_levels": sorted(df["version"].astype(str).unique().tolist()),
        "group_counts": group_counts,
        "retention_summary": retention_rates,
        "sum_gamerounds_summary": {
            "min": int(sg.min()),
            "median": float(sg.median()),
            "mean": float(sg.mean()),
            "sd": float(sg.std(ddof=1)),
            "p95": float(sg.quantile(0.95)),
            "p99": float(sg.quantile(0.99)),
            "p999": float(sg.quantile(0.999)),
            "max": int(sg.max()),
            "zero_rounds_share": float((sg == 0).mean()),
            "top_10_values": [int(x) for x in sg.sort_values(ascending=False).head(10).tolist()],
            "n_over_10000": int((sg > 10000).sum()),
        },
        "checks_passed": [
            "column_names_and_order",
            "expected_row_count",
            "no_missing_values",
            "no_duplicate_rows",
            "unique_userid",
            "version_levels",
            "non_negative_integer_gamerounds",
            "boolean_retention",
        ],
    }


def _extract_csv_bytes(content: bytes, url: str) -> bytes:
    """Return CSV bytes, extracting ``cookie_cats.csv`` if content is a zip archive."""
    if content[:2] == b"PK":
        with zipfile.ZipFile(BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise DataValidationError(f"zip archive from {url} contains no CSV")
            chosen = next((n for n in names if "cookie_cats" in n.lower()), names[0])
            return zf.read(chosen)
    return content


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(content)
    tmp.replace(path)


def download_cookie_cats(
    config_path: str | Path | None = None,
    dest: str | Path | None = None,
    manifest_path: str | Path | None = None,
    force: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download, validate and cache the Cookie Cats CSV; return manifest metadata.

    Existing valid files are reused unless ``force=True``.  URLs are tried in
    config order; each candidate must parse to the expected structure and
    match the configured SHA-256 checksum when one is set.
    """
    cfg = load_case_config(config_path)
    dcfg = cfg["dataset"]
    config_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    dest_path = Path(dest) if dest is not None else ROOT / dcfg["raw_path"]
    manifest_file = (
        Path(manifest_path) if manifest_path is not None else ROOT / dcfg["manifest_path"]
    )
    expected_sha = dcfg.get("expected_sha256") or None
    expected_rows = dcfg.get("expected_rows")
    expected_cols = dcfg.get("expected_columns")
    expected_counts = dcfg.get("expected_group_counts") or {}

    def _validate_bytes(content: bytes, source_url: str, sha: str) -> pd.DataFrame:
        bio = BytesIO(content)
        df = pd.read_csv(bio)
        quality = validate_cookie_cats(df, expected_rows=expected_rows, expected_columns=expected_cols)
        for arm, count in expected_counts.items():
            actual = int(quality["group_counts"].get(arm, -1))
            if actual != int(count):
                raise DataValidationError(
                    f"group count for {arm} is {actual}, expected {count}"
                )
        if expected_sha and sha != expected_sha:
            raise DataValidationError(
                f"SHA-256 mismatch from {source_url}: got {sha}, expected {expected_sha}"
            )
        return df

    if dest_path.exists() and not force:
        sha = sha256_file(dest_path)
        df = pd.read_csv(dest_path)
        quality = validate_cookie_cats(df, expected_rows=expected_rows, expected_columns=expected_cols)
        for arm, count in expected_counts.items():
            actual = int(quality["group_counts"].get(arm, -1))
            if actual != int(count):
                raise DataValidationError(
                    f"group count for {arm} is {actual}, expected {count}"
                )
        if expected_sha and sha != expected_sha:
            raise DataValidationError(
                f"existing {dest_path} SHA-256 {sha} != expected {expected_sha}; "
                "re-run download with --force"
            )
        manifest = _write_manifest(
            manifest_file, dcfg, "local-cache", sha, dest_path.stat().st_size, quality,
            expected_sha, config_file,
        )
        return manifest

    errors: list[str] = []
    for url in dcfg["urls"]:
        try:
            resp = requests.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
            raw = resp.content
            content = _extract_csv_bytes(raw, url)
            sha = hashlib.sha256(content).hexdigest()
            df = _validate_bytes(content, url, sha)
            quality = validate_cookie_cats(df, expected_rows=expected_rows, expected_columns=expected_cols)
            _atomic_write_bytes(dest_path, content)
            return _write_manifest(
                manifest_file, dcfg, url, sha, len(content), quality, expected_sha, config_file
            )
        except Exception as exc:  # noqa: BLE001 - report all mirror failures in one error
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "Could not download a valid Cookie Cats CSV from configured URLs:\n  "
        + "\n  ".join(errors)
    )


def _write_manifest(
    manifest_file: Path,
    dcfg: dict[str, Any],
    source_url: str,
    sha: str,
    n_bytes: int,
    quality: dict[str, Any],
    expected_sha: str | None,
    config_file: Path,
) -> dict[str, Any]:
    manifest = {
        "name": dcfg.get("name", "cookie_cats"),
        "source_page": dcfg.get("source_page"),
        "source_url": source_url,
        "configured_urls": list(dcfg.get("urls", [])),
        "fetched_at": datetime.now(UTC).isoformat(),
        "local_path": str(dcfg.get("raw_path", "data/cookie_cats.csv")),
        "sha256": sha,
        "expected_sha256": expected_sha,
        "checksum_matches": bool(expected_sha is None or sha == expected_sha),
        "bytes": int(n_bytes),
        "rows": int(quality["rows"]),
        "columns": quality["columns"],
        "group_counts": quality["group_counts"],
        "license_note": dcfg.get("license_note"),
        "config_file": str(config_file),
        "validation": {
            "checks_passed": quality["checks_passed"],
            "missing_values": quality["missing_values"],
            "duplicate_rows": quality["duplicate_rows"],
        },
        "retrieval_note": (
            "Kaggle is the canonical dataset page; when Kaggle direct download is "
            "unavailable (auth/captcha), a public mirror is used and verified by "
            "row count, columns, group counts and SHA-256."
        ),
    }
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_cookie_cats(
    path: str | Path | None = None,
    config_path: str | Path | None = None,
    verify_checksum: bool = True,
) -> pd.DataFrame:
    """Load and validate the Cookie Cats CSV, verifying its SHA-256 checksum."""
    cfg = load_case_config(config_path)
    dcfg = cfg["dataset"]
    data_path = Path(path) if path is not None else ROOT / dcfg["raw_path"]
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cookie Cats CSV not found at {data_path}. Run `python scripts/download_data.py` "
            "or `make data` first."
        )
    if verify_checksum and dcfg.get("expected_sha256"):
        actual = sha256_file(data_path)
        if actual != dcfg["expected_sha256"]:
            raise DataValidationError(
                f"{data_path} SHA-256 {actual} does not match expected "
                f"{dcfg['expected_sha256']}; delete and re-download."
            )
    df = pd.read_csv(data_path)
    validate_cookie_cats(
        df,
        expected_rows=dcfg.get("expected_rows"),
        expected_columns=dcfg.get("expected_columns"),
    )
    return df
