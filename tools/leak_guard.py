"""Data-leak guard: refuse files that could carry participant data.

Pre-commit passes the staged file names; CI runs it with --all over every
tracked file. Exit code 1 lists each offending file and the rule it broke.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

from leak_guard_scan import CODE_PATTERN, pid_problems, scannable_text, text_problems

MAX_BYTES = 2 * 1024 * 1024
PAGE_SUFFIXES = frozenset({".htm", ".html"})
PAGE_ALLOWED = ("pipeline/tests/fixtures/", "web/")
DATA_SUFFIXES = frozenset(
    {".parquet", ".csv", ".dat", ".feather", ".sav", ".zip", ".xlsx", ".xls"}
    | {".pkl", ".pickle", ".npy", ".npz", ".sqlite", ".db", ".sql", ".tsv", ".jsonl"}
)
LOCAL_ONLY_PREFIX = "docs/superpowers/"
DATA_ALLOWED = (
    "data/synthetic/",
    "data/results/",
    "pipeline/src/fbgc_pipeline/features/faithful/data/",
)
SQL_SCRIPTS_ALLOWED = ("infra/sql/",)  # role and schema scripts, never dumps
R_DATA_SUFFIXES = frozenset({".rdata", ".rda", ".rds"})
# public data, documents and the R reference: no private P-ID in them
PID_FREE_PREFIXES = ("data/synthetic/", "data/results/", "docs/", "r-reference/")
ALLOWLIST_PATH = Path(__file__).with_name("leak_guard_allowlist.txt")
WAVE_DIRS = ("wave1", "wave2")
JUNK_NAMES = frozenset({"__MACOSX", ".DS_Store", ".directory"})
OFF_WARNING = "exact-code check is off (FBGC_RAW_DIR unset or has no wave folders)"


def folder_code(name: str) -> str:
    return re.sub(r"\.zip$", "", name, flags=re.IGNORECASE).upper()


def load_allowlist(path: Path = ALLOWLIST_PATH) -> set[str]:
    if not path.is_file():
        return set()
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def load_private_codes(raw_dir: str | None) -> set[str]:
    """Real folder codes, read from the private zone when it exists on this machine."""
    if not raw_dir:
        return set()
    codes: set[str] = set()
    for wave in WAVE_DIRS:
        folder = Path(raw_dir) / wave
        if folder.is_dir():
            codes.update(
                folder_code(entry.name)
                for entry in folder.iterdir()
                if entry.is_dir() and entry.name not in JUNK_NAMES and entry.name[0] != "."
            )
    return codes


def path_problems(rel: str, size: int) -> list[str]:
    suffix = PurePosixPath(rel).suffix.lower()
    problems = []
    if size > MAX_BYTES:
        problems.append("larger than 2 MB")
    if rel.startswith(LOCAL_ONLY_PREFIX):
        problems.append("planning docs under docs/superpowers/ are local only")
    if suffix in R_DATA_SUFFIXES:
        problems.append("R data files are never committed")
    if suffix in PAGE_SUFFIXES and not rel.startswith(PAGE_ALLOWED):
        problems.append("HTML pages are only allowed in test fixtures and web/")
    sql_script = suffix == ".sql" and rel.startswith(SQL_SCRIPTS_ALLOWED)
    if suffix in DATA_SUFFIXES and not rel.startswith(DATA_ALLOWED) and not sql_script:
        problems.append("data files are only allowed in data/synthetic/ and data/results/")
    return problems


def check_file(
    rel: str, data: bytes, allowlist: set[str], private_codes: set[str], show_tokens: bool
) -> list[str]:
    suffix = PurePosixPath(rel).suffix.lower()  # taken before the name may be withheld
    in_public_data = rel.startswith((*PID_FREE_PREFIXES, *SQL_SCRIPTS_ALLOWED))
    problems = path_problems(rel, len(data))
    if any(code in rel.upper() for code in private_codes):
        problems.append("file name contains a real folder code")
        rel = "<file name withheld>"
    for token in sorted(set(CODE_PATTERN.findall(rel)) - allowlist):
        problems.append(
            "file name looks like a participant code" + (f": {token}" if show_tokens else "")
        )
        rel = rel if show_tokens else "<file name withheld>"
    text = scannable_text(suffix, data)
    if text is None:
        problems.append("unreadable Parquet file")
    else:
        problems += text_problems(text, allowlist, private_codes, show_tokens)
        if in_public_data:
            problems += pid_problems(text)
    return [f"{rel}: {problem}" for problem in problems]


def split_ls_files(output: str) -> list[str]:
    """Split `git ls-files -z` output; NUL separation keeps non-ASCII names unquoted."""
    return [name for name in output.split("\0") if name]


def tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"], check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return split_ls_files(result.stdout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refuse files that could carry participant data.")
    parser.add_argument("files", nargs="*")
    parser.add_argument("--all", action="store_true", help="check every tracked file")
    args = parser.parse_args(argv)
    allowlist = load_allowlist()
    raw_dir = os.environ.get("FBGC_RAW_DIR")
    private_codes = load_private_codes(raw_dir)
    show_tokens = not os.environ.get("CI")
    if show_tokens and not private_codes:
        print(OFF_WARNING, file=sys.stderr)
    problems: list[str] = []
    for name in tracked_files() if args.all else args.files:
        path = Path(name)
        if path.is_file():
            data = path.read_bytes()
            problems += check_file(path.as_posix(), data, allowlist, private_codes, show_tokens)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
