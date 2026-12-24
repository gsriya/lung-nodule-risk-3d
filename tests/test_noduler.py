import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pydicom.data import get_testdata_file
import pydicom
from noduler.dicom_prep import to_hu, lung_window, resample, crop_cube
from noduler.model import Nodule3DCNN, size_features
from noduler.metrics import ece, decile_score, rule_out, threshold_for_sensitivity, fit_temperature

def test_dicom_to_hu_on_real_ct_slice():
    ds = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
    hu = to_hu(ds)
    assert ds.Modality == "CT" and hu.shape == ds.pixel_array.shape
    assert np.allclose(hu, ds.pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept))
    w = lung_window(hu)
    assert w.min() >= 0 and w.max() <= 1

def test_resample_and_crop():
    vol = np.zeros((10, 20, 20), np.float32)
    out = resample(vol, (2.5, 0.7, 0.7))          # 2.5 mm slices -> 1 mm
    assert out.shape == (25, 14, 14)
    assert crop_cube(np.random.rand(40, 40, 40), (2, 20, 39)).shape == (28, 28, 28)   # near edge -> padded

def test_model_shapes():
    m = Nodule3DCNN()
    assert m(torch.zeros(2, 1, 28, 28, 28)).shape == (2,)
    assert size_features(np.random.rand(3, 28, 28, 28)).shape == (3, 4)

def test_metrics():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.7, 0.9])
    assert ece(y, y.astype(float)) == 0
    thr = threshold_for_sensitivity(y, p, 1.0)
    sens, ruled = rule_out(y, p, thr)
    assert sens == 1.0 and ruled == 1.0
    assert decile_score(np.linspace(0, 1, 100), np.array([0.0, 0.99])).tolist() == [1, 10]
    assert 0.25 <= fit_temperature(np.array([-3., -2., 2., 3.]), y.astype(float)) <= 5
