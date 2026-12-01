"""Match 2019 rows to P-IDs in memory, with the ID secret, exactly as `fbgc anonymize` numbers them.

The extraction table (private zone) gives every parsed profile's wave and folder code; the
same rows and the same keys as the anonymization give the same P-IDs. A code that appears in
both waves is ambiguous and left out (counted). Nothing here is written anywhere.
"""

from __future__ import annotations

import pandas as pd

from fbgc_pipeline.anonymize.pseudonyms import profile_pids, usable_profiles
from fbgc_pipeline.validate.legacy_table import normalise_codes


def pids_by_code(profiles: pd.DataFrame, secret: str) -> tuple[dict[str, str], int]:
    """(normalised folder code -> P-ID, number of ambiguous codes left out)."""
    usable = usable_profiles(profiles)
    codes = normalise_codes(usable["folder_code"]).tolist()
    pids = profile_pids(usable, secret)
    counts = pd.Series(codes).value_counts()
    ambiguous = set(counts[counts > 1].index)
    mapping = {code: pid for code, pid in zip(codes, pids, strict=True) if code not in ambiguous}
    return mapping, len(ambiguous)
