"""Minimal Stage-2 dataset for pixel-wise Rs and Kd estimation."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


NORMALIZATION_MEAN = np.asarray(
    [
        0.1768507, 0.16469789, 0.15553729, 0.19671217, 0.13384129,
        0.098255955, 8.912633, 99.072174, 2.2321265, 0.0, 1.7576288,
        -0.052082688, -0.0032176902, 281.45984, 289.1433, 619.46954,
        0.2700188, 289.6728, 934.2859, 0.597842, 0.00013658851,
        0.41164678, 0.0, 0.0, 620.6172,
    ],
    dtype=np.float32,
)

NORMALIZATION_STD = np.asarray(
    [
        0.18662699, 0.18123218, 0.18092658, 0.20106222, 0.13248615,
        0.10129763, 23.880108, 127.479904, 3.4877286, 1.0, 2.679901,
        1.9357216, 2.2630117, 12.701521, 11.3328905, 607.44916,
        0.37036502, 12.082714, 94.4538, 0.4030681, 0.0005419695,
        0.33682957, 1.0, 1.0, 856.78937,
    ],
    dtype=np.float32,
)


class Rs_stage2_res_Optimized_obsweighted(Dataset):
    """Load normalized 33-dimensional Stage-2 features and weighted labels."""

    def __init__(self, data_path):
        data_path = Path(data_path)
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        frame = pd.read_feather(data_path).reset_index(drop=True)
        self._validate_schema(frame)

        self.stations = frame["Station"].to_numpy()
        self.datetimes = frame["DateTime"].to_numpy()
        self.Rs_obs = frame["Rs"].to_numpy(dtype=np.float32)
        self.Rdif_obs = frame["Rdif"].to_numpy(dtype=np.float32)

        remote_features = frame.iloc[:, 13:-3].to_numpy(dtype=np.float32)
        spatial_features = frame.iloc[:, 2:5].to_numpy(dtype=np.float32)
        features = np.concatenate([remote_features, spatial_features], axis=1)
        features = np.nan_to_num(features, nan=-1.0)
        features = (features - NORMALIZATION_MEAN) / NORMALIZATION_STD

        temporal_features = np.asarray(frame.iloc[:, -2].tolist(), dtype=np.float32)
        if temporal_features.ndim != 2 or temporal_features.shape[1] != 8:
            raise ValueError(
                f"Expected temporal features with shape (N, 8), got {temporal_features.shape}."
            )
        features = np.concatenate([features, temporal_features], axis=1)
        if features.shape[1] != 33:
            raise ValueError(f"Expected 33 Stage-2 features, got {features.shape[1]}.")

        self.features = torch.from_numpy(features.astype(np.float32, copy=False))
        self.labels_rs = torch.from_numpy(frame.iloc[:, -3].to_numpy(dtype=np.float32))
        self.labels_rdif = torch.from_numpy(frame.iloc[:, -1].to_numpy(dtype=np.float32))
        self.weights_rs = torch.from_numpy(
            np.where(self.Rs_obs >= 0, 54.0, 1.0).astype(np.float32)
        )
        self.weights_rdif = torch.from_numpy(
            np.where(self.Rdif_obs >= 0, 366.0, 1.0).astype(np.float32)
        )

    @staticmethod
    def _validate_schema(frame):
        required = ["Station", "DateTime", "Rs", "Rdif"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise KeyError(f"Stage-2 data is missing columns: {missing}")
        expected_tail = ["stage2_label", "temporal_code", "stage2_label_dif"]
        if list(frame.columns[-3:]) != expected_tail:
            raise ValueError(
                f"Expected final columns {expected_tail}, got {list(frame.columns[-3:])}."
            )
        if len(frame.columns[13:-3]) != 22:
            raise ValueError(
                f"Expected 22 remote/reanalysis features, got {len(frame.columns[13:-3])}."
            )

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, index):
        return (
            self.features[index],
            self.labels_rs[index],
            self.labels_rdif[index],
            self.weights_rs[index],
            self.weights_rdif[index],
            index,
        )


__all__ = ["Rs_stage2_res_Optimized_obsweighted"]
