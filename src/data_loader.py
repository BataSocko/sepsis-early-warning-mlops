import numpy as np
import pandas as pd
from config import (
    DATA_RAW_DIR,
    FEATURE_RAW_COLS,
    PATIENT_ID_COL,
    RANDOM_SEED,
    SAMPLE_PSV_PATH,
    TARGET_COL,
)


def generate_synthetic_patient_psv(
    patient_id: int, has_sepsis: bool, rng: np.random.Generator
) -> pd.DataFrame:
    hours = int(rng.integers(24, 60))
    iculos = np.arange(1, hours + 1)

    hr = rng.normal(78, 8, size=hours)
    o2sat = np.clip(rng.normal(97.5, 1.2, size=hours), 85, 100)
    temp = rng.normal(36.8, 0.3, size=hours)
    sbp = rng.normal(120, 10, size=hours)
    dbp = rng.normal(75, 8, size=hours)
    map_val = (sbp + 2 * dbp) / 3.0
    resp = rng.normal(16, 2, size=hours)

    lactate = rng.normal(1.2, 0.3, size=hours)
    wbc = rng.normal(8.5, 2.0, size=hours)
    creatinine = rng.normal(0.9, 0.2, size=hours)
    platelets = rng.normal(240, 40, size=hours)

    labels = np.zeros(hours, dtype=int)

    if has_sepsis:
        onset = int(rng.integers(hours // 2, hours - 4))
        labels[max(0, onset - 6) :] = 1
        progression = np.linspace(0, 1, hours - onset)
        hr[onset:] += progression * rng.uniform(25, 40)
        temp[onset:] += progression * rng.uniform(1.5, 2.4)
        sbp[onset:] -= progression * rng.uniform(25, 40)
        map_val[onset:] = (sbp[onset:] + 2 * dbp[onset:]) / 3.0
        resp[onset:] += progression * rng.uniform(8, 14)
        lactate[onset:] += progression * rng.uniform(2.0, 4.5)
        wbc[onset:] += progression * rng.uniform(6.0, 12.0)
        platelets[onset:] -= progression * rng.uniform(60, 110)

    df = pd.DataFrame(
        {
            "HR": np.round(hr, 1),
            "O2Sat": np.round(o2sat, 1),
            "Temp": np.round(temp, 2),
            "SBP": np.round(sbp, 1),
            "MAP": np.round(map_val, 1),
            "DBP": np.round(dbp, 1),
            "Resp": np.round(resp, 1),
            "Lactate": np.round(lactate, 2),
            "WBC": np.round(wbc, 1),
            "Creatinine": np.round(creatinine, 2),
            "Platelets": np.round(platelets, 0),
            "Age": int(rng.integers(35, 85)),
            "Gender": int(rng.integers(0, 2)),
            "ICULOS": iculos,
            TARGET_COL: labels,
        }
    )

    for col in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        mask = rng.random(hours) < 0.75
        mask[0] = False
        df.loc[mask, col] = np.nan

    df[PATIENT_ID_COL] = f"p{patient_id:05d}"
    return df


def ensure_data_available(n_patients: int = 120) -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_files = list(DATA_RAW_DIR.glob("*.psv"))

    if len(existing_files) == 0:
        rng = np.random.default_rng(RANDOM_SEED)
        for i in range(1, n_patients + 1):
            has_sepsis = bool(rng.random() < 0.25)
            patient_df = generate_synthetic_patient_psv(i, has_sepsis, rng)
            file_path = DATA_RAW_DIR / f"p{i:05d}.psv"
            patient_df.drop(columns=[PATIENT_ID_COL]).to_csv(file_path, sep="|", index=False)

    if not SAMPLE_PSV_PATH.exists():
        rng_sample = np.random.default_rng(999)
        sample_df = generate_synthetic_patient_psv(99999, has_sepsis=True, rng=rng_sample)
        SAMPLE_PSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        sample_df.drop(columns=[PATIENT_ID_COL]).to_csv(SAMPLE_PSV_PATH, sep="|", index=False)


def load_all_psv_data() -> pd.DataFrame:
    ensure_data_available()
    all_dfs = []
    for psv_file in sorted(DATA_RAW_DIR.glob("*.psv")):
        df = pd.read_csv(psv_file, sep="|")
        for col in FEATURE_RAW_COLS:
            if col not in df.columns:
                df[col] = np.nan
        df[PATIENT_ID_COL] = psv_file.stem
        all_dfs.append(df)
    return pd.concat(all_dfs, ignore_index=True)
