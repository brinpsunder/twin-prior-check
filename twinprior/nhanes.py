"""Download NHANES 2021-2023 files and build one analysis frame of adults.

Only aggregate numbers may leave this project. The respondent number SEQN is
used to join the files inside build_frame and is dropped before returning.
"""
import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from twinprior import config

# Every SAS transport (XPORT) file starts with this record.
XPORT_HEADER = b"HEADER RECORD*******LIBRARY HEADER RECORD"
RETRY_WAIT_SECONDS = 3
TIMEOUT_SECONDS = 120

# Columns of the analysis frame, in order.
FRAME_COLUMNS = (
    "age", "sex", "income", "income_group", "bp_pills",
    "bmi_over_30", "high_bp", "high_chol", "diabetes",
    "weight", "weight_mec", "stratum", "psu",
)


def _fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "twin-prior-check"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def download(names=config.NHANES_FILES, raw_dir=config.RAW_DIR, force=False):
    """Download NHANES .xpt files into raw_dir and return their paths.

    Files that already exist are skipped unless force is True. A response that
    is not a SAS transport file (for example an HTML error page) is rejected.
    Each file is tried twice before giving up.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = [raw_dir / f"{name}.xpt" for name in names]
    todo = [(name, path) for name, path in zip(names, paths) if force or not path.exists()]
    if todo:
        print("Downloading NHANES 2021-2023 files from the CDC ...", flush=True)
    for name, path in todo:
        url = config.NHANES_URL.format(name=name)
        error = None
        for attempt in range(2):
            if attempt > 0:
                time.sleep(RETRY_WAIT_SECONDS)
            try:
                data = _fetch(url)
            except OSError as exc:  # URLError and timeouts are OSErrors
                error = exc
                continue
            if not data.startswith(XPORT_HEADER):
                error = ValueError("the response is not a SAS transport file")
                continue
            partial = path.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(path)
            error = None
            break
        if error is not None:
            raise RuntimeError(
                f"Could not download {name}: {error}. "
                f"Download it by hand from {url} and save it as {path}."
            )
    return paths


def read_xpt(path):
    """Read one SAS transport file into a DataFrame.

    pandas reads a stored zero as about 5.4e-79 (an artefact of the IBM
    floating point format in XPORT files); such values are set back to 0.
    """
    frame = pd.read_sas(path, format="xport", encoding="infer")
    for column in frame.columns:
        if pd.api.types.is_float_dtype(frame[column]):
            frame.loc[frame[column].abs() < 1e-70, column] = 0.0
    return frame


def load_raw(raw_dir=config.RAW_DIR, names=config.NHANES_FILES):
    """Read all NHANES files into a dict {file name: DataFrame}."""
    raw = {}
    for name in names:
        path = Path(raw_dir) / f"{name}.xpt"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run the download first "
                f"(python -m twinprior results) or fetch it from "
                f"{config.NHANES_URL.format(name=name)}."
            )
        raw[name] = read_xpt(path)
    return raw


def file_manifest(raw_dir=config.RAW_DIR, names=config.NHANES_FILES):
    """Return name, size in bytes and SHA-256 of each raw file."""
    rows = []
    for name in names:
        path = Path(raw_dir) / f"{name}.xpt"
        data = path.read_bytes()
        rows.append({
            "name": name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    return pd.DataFrame(rows, columns=["name", "bytes", "sha256"])


def _answer(series, valid):
    """Keep only valid answer codes; refused (7, 77), don't know (9, 99)
    and missing become NaN."""
    return series.where(series.isin(valid))


def _clean_weight(weight):
    """Set weights below 1 to 0.

    A weight of 0 marks a person who was not examined or gave no blood
    sample. Real weights are in the thousands, so anything below 1 is a
    stored zero that was read back as a tiny number (see read_xpt).
    """
    return weight.where(weight >= 1, 0.0)


def _at_least(values, cutoff):
    """1.0 if values >= cutoff, 0.0 if below, NaN if missing."""
    return np.where(values.isna(), np.nan, (values >= cutoff).astype(float))


def build_frame(raw):
    """Join the NHANES files and return one row per adult with a blood sample.

    Sample: age >= 20, interviewed and examined (RIDSTATR == 2) and a
    positive phlebotomy weight (WTPH2YR > 0). Pregnant women are not excluded.

    Columns (all numeric except income_group):
      age          years, RIDAGEYR (top-coded at 80 by NCHS)
      sex          0 = male, 1 = female (RIAGENDR 1 / 2)
      income       family income to poverty ratio INDFMPIR (top-coded at 5)
      income_group "low" (< 1.3), "middle" (1.3 to < 3.5), "high" (>= 3.5)
      bp_pills     1 takes prescribed blood-pressure medication, 0 does not
      bmi_over_30, high_bp, high_chol, diabetes   1 / 0
      weight       phlebotomy weight WTPH2YR (diabetes uses a blood analyte)
      weight_mec   exam weight WTMEC2YR, for a sensitivity run only
      stratum, psu SDMVSTRA, SDMVPSU
    NaN marks a missing, refused or unknown value. SEQN is not returned.
    """
    keep = {
        "DEMO_L": ["RIDSTATR", "RIDAGEYR", "RIAGENDR", "INDFMPIR",
                   "WTMEC2YR", "SDMVSTRA", "SDMVPSU"],
        "DIQ_L": ["DIQ010"],
        "GHB_L": ["LBXGH", "WTPH2YR"],
        "BPQ_L": ["BPQ020", "BPQ150"],
        "BMX_L": ["BMXBMI"],
        "BPXO_L": ["BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3"],
        "TCHOL_L": ["LBXTC"],
    }
    data = raw["DEMO_L"][["SEQN"] + keep["DEMO_L"]]
    for name, columns in keep.items():
        if name != "DEMO_L":
            data = data.merge(raw[name][["SEQN"] + columns], on="SEQN", how="left")

    # Definition: docs/method.md §1
    # Adults who were examined (RIDSTATR 2 = interviewed and MEC examined)
    # and gave a blood sample (phlebotomy weight > 0).
    data = data.assign(WTPH2YR=_clean_weight(data["WTPH2YR"]),
                       WTMEC2YR=_clean_weight(data["WTMEC2YR"]))
    adult = (data["RIDAGEYR"] >= config.ADULT_AGE) & (data["RIDSTATR"] == 2)
    data = data[adult & (data["WTPH2YR"] > 0)].reset_index(drop=True)

    out = pd.DataFrame(index=data.index)
    out["age"] = data["RIDAGEYR"].astype(float)
    # Definition: docs/method.md §1
    out["sex"] = data["RIAGENDR"].map({1: 0.0, 2: 1.0})

    # Definition: docs/method.md §1
    income = data["INDFMPIR"].astype(float)
    out["income"] = income
    group = pd.Series(np.nan, index=data.index, dtype=object)
    group[income < config.INCOME_LOW] = "low"
    group[(income >= config.INCOME_LOW) & (income < config.INCOME_HIGH)] = "middle"
    group[income >= config.INCOME_HIGH] = "high"
    out["income_group"] = group

    # Definition: docs/method.md §1
    # BPQ150 (taking prescribed medication: 1 yes, 2 no) is asked only when
    # BPQ020 (ever told high blood pressure: 1 yes, 2 no) is 1. Anyone never
    # told counts as not taking pills; refused / don't know stay unknown.
    told = _answer(data["BPQ020"], [1, 2])
    pills = _answer(data["BPQ150"], [1, 2])
    bp_pills = pd.Series(np.nan, index=data.index)
    bp_pills[told == 2] = 0.0
    bp_pills[(told == 1) & (pills == 1)] = 1.0
    bp_pills[(told == 1) & (pills == 2)] = 0.0
    out["bp_pills"] = bp_pills

    # Definition: docs/method.md §1
    out["bmi_over_30"] = _at_least(data["BMXBMI"], config.BMI_CUTOFF)
    systolic = data[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1, skipna=True)
    diastolic = data[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1, skipna=True)
    high_bp = pd.Series(np.nan, index=data.index)
    measured = systolic.notna() | diastolic.notna()
    high_bp[measured] = 0.0
    high_bp[(systolic >= config.SYSTOLIC_CUTOFF) | (diastolic >= config.DIASTOLIC_CUTOFF)] = 1.0
    out["high_bp"] = high_bp
    out["high_chol"] = _at_least(data["LBXTC"], config.CHOL_CUTOFF)

    # Definition: docs/method.md §1
    # DIQ010 (doctor ever said diabetes): 1 yes, 2 no, 3 borderline.
    # diabetes = 1 if DIQ010 is yes or HbA1c (LBXGH) >= 6.5 %;
    #            0 if DIQ010 is no or borderline and HbA1c < 6.5 %;
    #            NaN otherwise (no HbA1c without a "yes", or no valid answer
    #            with a normal HbA1c).
    told_diabetes = _answer(data["DIQ010"], [1, 2, 3])
    hba1c = data["LBXGH"].where(data["LBXGH"] > 0)  # 0 would mean "no lab result"
    diabetes = pd.Series(np.nan, index=data.index)
    diabetes[told_diabetes.isin([2, 3]) & (hba1c < config.DIABETES_HBA1C)] = 0.0
    diabetes[(told_diabetes == 1) | (hba1c >= config.DIABETES_HBA1C)] = 1.0
    out["diabetes"] = diabetes

    out["weight"] = data["WTPH2YR"].astype(float)
    out["weight_mec"] = data["WTMEC2YR"].astype(float)
    out["stratum"] = data["SDMVSTRA"].astype(int)
    out["psu"] = data["SDMVPSU"].astype(int)
    return out[list(FRAME_COLUMNS)]
