import random
import shutil
from pathlib import Path

import pandas as pd


def select_and_copy_samples(
    raw_dir: Path,
    output_dir: Path,
    num_sepsis: int = 3,
    num_non_sepsis: int = 5,
    seed: int = 42,
) -> None:
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    for existing_file in output_dir.glob("*.psv"):
        existing_file.unlink()

    all_files = sorted(raw_dir.rglob("*.psv"))
    if not all_files:
        raise FileNotFoundError(f"No .psv files found in {raw_dir}")

    sepsis_files = []
    non_sepsis_files = []

    for file_path in all_files:
        df = pd.read_csv(file_path, sep="|", usecols=["SepsisLabel"])
        if (df["SepsisLabel"] == 1).any():
            sepsis_files.append(file_path)
        else:
            non_sepsis_files.append(file_path)

    if len(sepsis_files) < num_sepsis or len(non_sepsis_files) < num_non_sepsis:
        raise ValueError(
            f"Insufficient files found: {len(sepsis_files)} sepsis, "
            f"{len(non_sepsis_files)} non-sepsis."
        )

    selected_sepsis = random.sample(sepsis_files, num_sepsis)
    selected_non_sepsis = random.sample(non_sepsis_files, num_non_sepsis)

    for src_path in selected_sepsis:
        shutil.copy2(src_path, output_dir / f"sepsis_{src_path.name}")

    for src_path in selected_non_sepsis:
        shutil.copy2(src_path, output_dir / f"healthy_{src_path.name}")

    print(
        f"Successfully copied {len(selected_sepsis)} sepsis and "
        f"{len(selected_non_sepsis)} non-sepsis files to {output_dir}"
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_data_dir = project_root / "data" / "raw"
    sample_output_dir = project_root / "data" / "sample_for_streamlit"

    select_and_copy_samples(raw_data_dir, sample_output_dir)
