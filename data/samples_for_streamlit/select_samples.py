import shutil
from pathlib import Path
from turtle import pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/samples_for_streamlit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sepsis_candidates = []
healthy_candidates = []


psv_files = sorted(RAW_DIR.rglob("*.psv"))
print(f"Skeniram {len(psv_files)} fajlova...")

for file_path in psv_files:
    df = pd.read_csv(file_path, sep="|")
    n_rows = len(df)

    if not (24 <= n_rows <= 72):
        continue

    has_lactate = df["Lactate"].notna().sum() >= 2
    vitals_completeness = df[["HR", "O2Sat", "Temp", "SBP", "Resp"]].notna().mean().mean()

    if vitals_completeness < 0.75:
        continue

    has_sepsis = df["SepsisLabel"].max() == 1

    score = vitals_completeness + (0.5 if has_lactate else 0.0)

    if has_sepsis:
        sepsis_candidates.append((score, file_path))
    else:
        healthy_candidates.append((score, file_path))

sepsis_candidates.sort(key=lambda x: x[0], reverse=True)
healthy_candidates.sort(key=lambda x: x[0], reverse=True)

selected_sepsis = [x[1] for x in sepsis_candidates[:3]]
selected_healthy = [x[1] for x in healthy_candidates[:5]]

print("\n--- Sepsis Cases (3) ---")
for idx, path in enumerate(selected_sepsis, 1):
    dest = OUT_DIR / f"sepsis_{idx}_{path.name}"
    shutil.copy(path, dest)
    print(f"Kopirano: {dest}")

print("\n--- Non-Sepsis Cases (5) ---")
for idx, path in enumerate(selected_healthy, 1):
    dest = OUT_DIR / f"no_sepsis_{idx}_{path.name}"
    shutil.copy(path, dest)
    print(f"Kopirano: {dest}")
