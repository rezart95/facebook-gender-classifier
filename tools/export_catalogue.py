"""Export the expanded feature catalogue for the website (web/src/data/catalogue.json).

The website is a separate app and does not run Python, so the catalogue's templates are
expanded here once. `tools/tests/test_export_catalogue.py` fails when the file is stale.

    uv run python tools/export_catalogue.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fbgc_core.catalogue import default_catalogue

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "data" / "catalogue.json"


def catalogue_json() -> str:
    features = [
        {
            "key": spec.key,
            "family": spec.family,
            "origin": spec.origin,
            "unit": spec.unit,
            "count": spec.is_count,
            "en": spec.description_en,
            "it": spec.description_it,
        }
        for spec in default_catalogue().features
    ]
    return json.dumps({"features": features}, ensure_ascii=False, indent=1) + "\n"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(catalogue_json(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(OUT.parents[3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
