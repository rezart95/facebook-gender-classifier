"""2019 rows meet their P-IDs in memory, numbered exactly as `fbgc anonymize` numbers them."""

import pandas as pd

from fbgc_ml.data.pid_map import pids_by_code
from fbgc_pipeline.anonymize.pseudonyms import pid_key, pseudonymous_ids

SECRET = "test-secret-" + "y" * 40


def code(i: int) -> str:
    return "QZ" + str(20000 + i)


def test_the_map_gives_the_anonymization_pids() -> None:
    profiles = pd.DataFrame(
        {
            "folder_code": [code(1), code(2), code(3), code(4)],
            "wave": [1, 2, 1, 2],
            "status": ["ok", "ok", "excluded", "ok"],
            "gender": ["F", "M", "F", None],
        }
    )
    mapping, ambiguous = pids_by_code(profiles, SECRET)
    expected = pseudonymous_ids([pid_key(1, code(1)), pid_key(2, code(2))], SECRET)
    assert mapping == {code(1): expected[0], code(2): expected[1]}
    assert ambiguous == 0


def test_codes_are_normalised_and_a_code_in_both_waves_is_left_out() -> None:
    profiles = pd.DataFrame(
        {
            "folder_code": [code(5).lower() + ".zip", code(6), code(6)],
            "wave": [1, 1, 2],
            "status": ["ok", "ok", "ok"],
            "gender": ["F", "F", "M"],
        }
    )
    mapping, ambiguous = pids_by_code(profiles, SECRET)
    assert list(mapping) == [code(5)]
    assert ambiguous == 1
