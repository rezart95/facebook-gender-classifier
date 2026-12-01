"""A fake 2019 bundle: three invented RData files with the 2019 layout and no real value.

The feature table has the real 2019 column names (core/tests/data/legacy_2019_columns.txt,
public) and invented numbers; the info table has invented names; codes are built at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_pipeline.anonymize.pseudonyms import profile_pids, usable_profiles
from fbgc_pipeline.extract.options import FaithfulOptions

COLUMNS_FILE = Path(__file__).resolve().parents[2] / "core/tests/data/legacy_2019_columns.txt"
CODE = "CODICE.ZIP"
PEOPLE = 324
SECRET = "fake-secret-" + "z" * 40
SIGNAL = (
    "msg_freq_ore.04",
    "others_personal.oppresso",
    "others_grp.conto",
    "wall_freq_ore.00",
    "wall_freq_giorni.domenic",
    "wall_azioni.w_nuovaFoto",
    "others_grp.senti",
    "user_personal.incubo",
    "msg_n_user",
    "wall_freq_ore.09",
)


@dataclass(frozen=True)
class LegacyBundle:
    features: Path
    scales: Path
    info: Path
    labels: list[float]  # per merged row, M = 1
    scale_columns: list[str]


def fake_code(i: int) -> str:
    return "QZ" + str(10000 + i)


def feature_frame(rng: np.random.Generator, y: np.ndarray) -> pd.DataFrame:
    names = COLUMNS_FILE.read_text(encoding="utf-8").split()
    frame = pd.DataFrame(0.0, index=range(PEOPLE), columns=names)
    share = np.clip(0.58 - 0.12 * y + rng.normal(0, 0.1, PEOPLE), 0.05, 1.0)
    frame["msg_MFprops.femmine"] = share
    frame["msg_MFprops.maschi"] = 1.0 - share
    frame["msg_mess_medi_friend"] = np.exp(rng.normal(3.2, 1.0, PEOPLE))
    frame["msg_nchar_stats.nchar_per_text.Mean"] = 56 - 9 * y + rng.gamma(2.0, 6.0, PEOPLE)
    for name in SIGNAL:
        frame[name] = rng.normal(0.4 * y, 1.0, PEOPLE)
    frame[CODE] = [fake_code(i) for i in range(PEOPLE)]
    duplicate = frame.iloc[[40]]
    return pd.concat([frame.iloc[:282], duplicate, frame.iloc[282:]], ignore_index=True)


def info_frame(rng: np.random.Generator, y: np.ndarray) -> pd.DataFrame:
    codes = [fake_code(i) for i in range(PEOPLE + 20)]
    sesso = ["M" if v else "F" for v in y] + ["F"] * 20
    info = pd.DataFrame({CODE: codes, "sesso": sesso})
    for column in ("nome", "email", "dataNascita", "cittaNatale", "situazSentim", "eta", "x"):
        info[column] = [f"invented-{column}-{i}" for i in range(len(info))]
    info = info.iloc[rng.permutation(len(info))].reset_index(drop=True)
    return pd.concat([info.iloc[:300], info.iloc[[10]], info.iloc[300:]], ignore_index=True)


def scale_frame(rng: np.random.Generator) -> tuple[pd.DataFrame, list[str]]:
    columns = [f"scale_{i:02d}" for i in range(1, 63)]
    codes = [fake_code(i) for i in range(300)] + [fake_code(i) for i in range(400, 430)]
    scales = pd.DataFrame(rng.normal(3.0, 0.6, (len(codes), 62)), columns=columns)
    for column in columns[33:57]:
        scales[column] = "text"  # the block the 2019 script dropped by position
    scales.insert(0, CODE, codes)
    first = scales.iloc[[5]].assign(**{columns[0]: 99.0})
    return pd.concat([first, scales], ignore_index=True), columns


@pytest.fixture
def legacy_bundle(tmp_path: Path) -> LegacyBundle:
    rng = np.random.default_rng(2019)
    y = (rng.uniform(size=PEOPLE) < 0.2).astype(float)
    paths = {name: tmp_path / f"{name}.RData" for name in ("features", "scales", "info")}
    pyreadr.write_rdata(str(paths["features"]), feature_frame(rng, y), df_name="dati")
    pyreadr.write_rdata(str(paths["info"]), info_frame(rng, y), df_name="dati")
    scales, columns = scale_frame(rng)
    pyreadr.write_rdata(str(paths["scales"]), scales, df_name="dati")
    return LegacyBundle(paths["features"], paths["scales"], paths["info"], list(y), columns)


def fake_private_zone(bundle, private: Path) -> None:
    """An extraction table and anonymized tables for the fake people (one has no export)."""
    merged = load_legacy_2019(bundle.features, bundle.scales, bundle.info)
    gender = merged.label.map({1.0: "M", 0.0: "F"})
    profiles = pd.DataFrame(
        {"folder_code": merged.codes, "wave": 1, "status": "ok", "gender": gender}
    ).iloc[1:]
    (private / "extract").mkdir(parents=True)
    profiles.to_parquet(private / "extract" / f"faithful_{FaithfulOptions().label}.parquet")
    usable = usable_profiles(profiles)
    pids = profile_pids(usable, SECRET)
    people = pd.DataFrame(
        {
            "pid": pids,
            "wave": 1,
            "gender": usable["gender"].to_numpy(),
            "age_band": "all",
            "relationship": "unknown",
            "has_messages": True,
            "has_survey": True,
        }
    )
    to_key = default_catalogue().legacy_to_key()
    columns = [c for c in merged.table.columns if c in to_key]
    wide = merged.table.iloc[1:][columns].rename(columns=to_key).assign(pid=pids)
    long = wide.melt(id_vars="pid", var_name="feature_key", value_name="value").dropna()
    (private / "anonymized").mkdir()
    people.to_parquet(private / "anonymized" / "participants.parquet", index=False)
    long.to_parquet(private / "anonymized" / "features_long.parquet", index=False)


@pytest.fixture
def zone(legacy_bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    private = tmp_path / "private"
    (tmp_path / "raw").mkdir()
    fake_private_zone(legacy_bundle, private)
    monkeypatch.setenv("FBGC_RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("FBGC_PRIVATE_DIR", str(private))
    monkeypatch.setenv("FBGC_ID_SECRET", SECRET)
    return private


@pytest.fixture
def id_secret() -> str:
    return SECRET
