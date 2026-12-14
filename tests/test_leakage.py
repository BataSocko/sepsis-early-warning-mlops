import pandas as pd

from src.features import build_features


def test_no_future_data_leakage():
    df_original = pd.DataFrame(
        {
            "PatientID": ["p1"] * 5,
            "ICULOS": [1, 2, 3, 4, 5],
            "HR": [80.0, 82.0, 85.0, 90.0, 95.0],
            "O2Sat": [98.0, 98.0, 97.0, 96.0, 95.0],
            "Temp": [36.8, 36.9, 37.0, 37.2, 37.5],
            "SBP": [120.0, 118.0, 115.0, 110.0, 105.0],
            "MAP": [85.0, 84.0, 82.0, 78.0, 75.0],
            "DBP": [70.0, 70.0, 68.0, 65.0, 62.0],
            "Resp": [16.0, 16.0, 17.0, 18.0, 20.0],
            "Lactate": [1.1, None, None, None, 1.5],
            "WBC": [8.0, None, None, None, 10.0],
            "Creatinine": [0.9, None, None, None, 1.0],
            "Platelets": [240.0, None, None, None, 220.0],
            "Age": [60] * 5,
            "Gender": [1] * 5,
        }
    )

    df_modified_future = df_original.copy()
    df_modified_future.loc[4, "HR"] = 190.0
    df_modified_future.loc[4, "Lactate"] = 9.9

    feat_orig = build_features(df_original)
    feat_mod = build_features(df_modified_future)

    pd.testing.assert_frame_equal(feat_orig.iloc[:4], feat_mod.iloc[:4])
