"""Minimal Stage-1 datasets for total and diffuse radiation estimation."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


METEOROLOGICAL_COLUMNS = ["PRS", "TEM", "RHU", "VIS_m", "SSH_value", "PRE"]
SPATIAL_COLUMNS = ["lat", "lon", "alt"]
TEMPORAL_COLUMN = "temporal_code"
MATCHING_COLUMN = "Matching_Indices"

RS_VALIDATION_STATIONS = [
    54511, 51463, 51828, 56187, 53704, 57516, 57181,
    59287, 57687, 50953, 58238, 55228, 52818,
]


def _read_feather(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_feather(path).reset_index(drop=True)


def _matching_positions(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    return [int(item) for item in text.split(",") if item.strip()]


def _temporal_code(value):
    code = np.asarray(value, dtype=np.float32).reshape(-1)
    if code.size != 8:
        raise ValueError(f"Expected an 8-element temporal code, got {code.size}.")
    return code


def _station_features(row, include_rs=False, rs_column=None):
    meteorology = row[METEOROLOGICAL_COLUMNS].to_numpy(dtype=np.float32)
    parts = [meteorology]
    if include_rs:
        if rs_column is None or rs_column not in row.index:
            raise KeyError(f"Missing Stage-1 Rs input column: {rs_column!r}")
        parts.append(np.asarray([row[rs_column]], dtype=np.float32))
    parts.extend(
        [
            _temporal_code(row[TEMPORAL_COLUMN]),
            row[SPATIAL_COLUMNS].to_numpy(dtype=np.float32),
        ]
    )
    return np.concatenate(parts).astype(np.float32, copy=False)


def _pad_sequence(sequence, max_length):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape[0] > max_length:
        raise ValueError(
            f"Station sequence length {sequence.shape[0]} exceeds max_length={max_length}."
        )
    mask = np.zeros(max_length, dtype=np.float32)
    mask[: sequence.shape[0]] = 1.0
    padded = np.zeros((max_length, sequence.shape[1]), dtype=np.float32)
    padded[: sequence.shape[0]] = sequence
    return torch.from_numpy(padded), torch.from_numpy(mask)


class Rs_uniform(Dataset):
    """Build target-plus-neighbor sequences for Stage-1 Rs estimation."""

    def __init__(
        self,
        data_path,
        base_path,
        inference=False,
        kfold=False,
        max_length=47,
    ):
        self.inference = inference
        self.max_length = max_length
        self.Rs_df = _read_feather(data_path)
        self.base_df = _read_feather(base_path)
        self.validation_stations = [] if kfold or inference else RS_VALIDATION_STATIONS
        self._validate_schema()

    def _validate_schema(self):
        target_required = (
            ["Station", "Rs_MJ", MATCHING_COLUMN, TEMPORAL_COLUMN]
            + METEOROLOGICAL_COLUMNS
            + SPATIAL_COLUMNS
        )
        base_required = ["Station", TEMPORAL_COLUMN] + METEOROLOGICAL_COLUMNS + SPATIAL_COLUMNS
        for name, frame, required in (
            ("Rs target", self.Rs_df, target_required),
            ("Rs base", self.base_df, base_required),
        ):
            missing = [column for column in required if column not in frame.columns]
            if missing:
                raise KeyError(f"{name} is missing columns: {missing}")

    def __len__(self):
        return len(self.Rs_df)

    def __getitem__(self, index):
        target = self.Rs_df.iloc[index]
        positions = _matching_positions(target[MATCHING_COLUMN])
        if positions and (min(positions) < 0 or max(positions) >= len(self.base_df)):
            raise IndexError(f"Invalid Rs base position at target row {index}.")

        if self.validation_stations and int(target["Station"]) not in self.validation_stations:
            positions = [
                position
                for position in positions
                if int(self.base_df.iloc[position]["Station"]) not in self.validation_stations
            ]

        rows = [_station_features(target)]
        rows.extend(_station_features(self.base_df.iloc[position]) for position in positions)
        features, mask = _pad_sequence(rows, self.max_length)

        if self.inference:
            return features, mask, torch.tensor(index, dtype=torch.int64)

        label = torch.tensor([target["Rs_MJ"]], dtype=torch.float32)
        return features, mask, label


class Rdif_Kd_uniform(Dataset):
    """Build Stage-1 diffuse-fraction sequences conditioned on expanded Rs."""

    ALTITUDE_MEAN = 614.89954
    ALTITUDE_STD = 845.7978

    def __init__(self, data_path, base_path, inference=False, max_length=None):
        self.inference = inference
        self.max_length = max_length or (47 if inference else 34)
        self.Rdif_df = _read_feather(data_path)
        self.base_df = _read_feather(base_path)
        self._validate_schema()

    def _validate_schema(self):
        target_required = (
            ["Station", "Rs_MJ", MATCHING_COLUMN, TEMPORAL_COLUMN]
            + METEOROLOGICAL_COLUMNS
            + SPATIAL_COLUMNS
        )
        if not self.inference:
            target_required.append("Rdif_MJ")
        base_required = (
            ["Station", "Predicted_Rs", TEMPORAL_COLUMN]
            + METEOROLOGICAL_COLUMNS
            + SPATIAL_COLUMNS
        )
        for name, frame, required in (
            ("Rdif target", self.Rdif_df, target_required),
            ("Rdif base", self.base_df, base_required),
        ):
            missing = [column for column in required if column not in frame.columns]
            if missing:
                raise KeyError(f"{name} is missing columns: {missing}")

    def __len__(self):
        return len(self.Rdif_df)

    def __getitem__(self, index):
        target = self.Rdif_df.iloc[index]
        positions = _matching_positions(target[MATCHING_COLUMN])
        if positions and (min(positions) < 0 or max(positions) >= len(self.base_df)):
            raise IndexError(f"Invalid Rdif base position at target row {index}.")

        rows = [_station_features(target, include_rs=True, rs_column="Rs_MJ")]
        rows.extend(
            _station_features(
                self.base_df.iloc[position], include_rs=True, rs_column="Predicted_Rs"
            )
            for position in positions
        )
        sequence = np.asarray(rows, dtype=np.float32)
        sequence[:, -1] = (
            sequence[:, -1] - self.ALTITUDE_MEAN
        ) / self.ALTITUDE_STD
        features, mask = _pad_sequence(sequence, self.max_length)
        rs_input = torch.tensor([target["Rs_MJ"]], dtype=torch.float32)

        if self.inference:
            return features, mask, rs_input, torch.tensor(index, dtype=torch.int64)

        rdif_label = torch.tensor([target["Rdif_MJ"]], dtype=torch.float32)
        kd_label = rdif_label / (rs_input + 1.0e-4)
        sample_weight = torch.tensor(20.0 if int(target["Station"]) == 55591 else 1.0)
        return features, mask, rs_input, rdif_label, kd_label, sample_weight


__all__ = ["Rs_uniform", "Rdif_Kd_uniform", "RS_VALIDATION_STATIONS"]
