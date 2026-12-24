"""Load NoduleMNIST3D (LIDC-IDRI nodules, 28^3 cubes at 1 mm, label 0 = benign, 1 = malignant)."""
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "nodulemnist3d.npz"

def load(path=DATA):
    d = np.load(path)
    out = {}
    for s in ("train", "val", "test"):
        x = d[f"{s}_images"].astype(np.float32) / 255.0
        y = d[f"{s}_labels"].ravel().astype(np.int64)
        out[s] = (x, y)
    return out
