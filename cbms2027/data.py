import os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .augment import augment, resample
from .adaptive_augmentation import class_aware_probabilities

def read_signal(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".mat":
        x = loadmat(path)["val"]
    elif suffix == ".h5":
        import h5py
        with h5py.File(path) as f: x = f["ecg"][()]
    elif suffix == ".npy":
        x = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as f: x = f["ecg"]
    else: raise ValueError(f"Unsupported file: {path}")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2 and x.shape[0] != 12 and x.shape[1] == 12: x = x.T
    if x.ndim != 2 or x.shape[0] != 12 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid ECG shape/values: {path}, {x.shape}")
    return x

def normalize(x, mode):
    if mode == "minmax":
        lo = x.min(axis=1, keepdims=True)
        return (x-lo)/np.maximum(x.max(axis=1,keepdims=True)-lo,1e-6)
    if mode == "none":
        return x
    raise ValueError(mode)

def metadata(row):
    try: age = float(row.age)
    except (ValueError,TypeError): age = np.nan
    age = age/100 if np.isfinite(age) and 0 <= age <= 120 else 0
    sex = str(row.gender).lower()
    return np.array([age, sex in {"f","female"}, sex in {"m","male"}], dtype=np.float32)

class ECGDataset:
    def __init__(self, df, labels, config, training):
        self.rows = list(df.itertuples(index=False))
        self.targets = df[labels].to_numpy(dtype=np.float32)
        self.config = config
        self.training = training
        self.rng = None
        policy = config.get("augmentation_policy", "fixed")
        if policy not in {"fixed", "class_aware"}:
            raise ValueError("Unknown augmentation policy")
        self.probabilities = None
        if training and policy == "class_aware":
            self.probabilities = class_aware_probabilities(
                self.targets, config["probability"],
                config.get("rarity_power", .5),
                config.get("rarity_max_multiplier", 3.),
                config.get("rarity_probability_cap", .9))
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        import torch
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (2**32))
        row = self.rows[i]
        c = self.config
        x = read_signal(row.path)
        fs = c["fs"]
        x = resample(x, row.fs, fs).astype(np.float32)
        width = c["samples"]
        if x.shape[1] > width:
            start = int(self.rng.integers(0,x.shape[1]-width+1)) if self.training else (x.shape[1]-width)//2
            x = x[:,start:start+width]
        status = "not_selected"
        if self.training:
            prob = c["probability"] if self.probabilities is None else float(self.probabilities[i])
            x,status = augment(x,fs,c["augmentation"],self.rng,prob,c["time_strength"],c["amplitude_strength"])
        x = normalize(x,c["normalization"])
        if x.shape[1] < width:
            n = width-x.shape[1]
            left = int(self.rng.integers(0,n+1)) if self.training else n//2
            x = np.pad(x,((0,0),(left,n-left)))
        return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)),torch.from_numpy(metadata(row)),torch.from_numpy(self.targets[i]),status
