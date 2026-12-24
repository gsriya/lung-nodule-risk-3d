"""CT DICOM preprocessing: raw pixels -> Hounsfield units -> lung window -> 1 mm resampling -> nodule cube."""
import numpy as np
import pydicom
from scipy.ndimage import zoom

def to_hu(ds):
    """Convert a CT slice to Hounsfield units using RescaleSlope/Intercept."""
    img = ds.pixel_array.astype(np.float32)
    return img * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))

def lung_window(hu, low=-1000, high=400):
    """Clip to a lung window and scale to 0..1 (air -> 0, soft tissue/bone -> 1)."""
    return (np.clip(hu, low, high) - low) / (high - low)

def load_series(paths):
    """Load a CT series (one file per slice), sort by position, return HU volume (z, y, x) and spacing (mm)."""
    slices = [pydicom.dcmread(p) for p in paths]
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    vol = np.stack([to_hu(s) for s in slices])
    dz = abs(float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2])) if len(slices) > 1 \
        else float(getattr(slices[0], "SliceThickness", 1.0))
    dy, dx = (float(v) for v in slices[0].PixelSpacing)
    return vol, (dz, dy, dx)

def resample(vol, spacing, new=(1.0, 1.0, 1.0)):
    """Resample to isotropic voxels so a 28-voxel cube is 28 mm wide whatever the scanner."""
    factors = [s / n for s, n in zip(spacing, new)]
    return zoom(vol, factors, order=1)

def crop_cube(vol, center, size=28):
    """Cut a size^3 cube around a nodule centre (z, y, x), padding with air if near the edge."""
    half = size // 2
    pad = np.pad(vol, half, mode="constant", constant_values=vol.min())
    z, y, x = (int(c) + half for c in center)
    return pad[z - half:z + half, y - half:y + half, x - half:x + half]
