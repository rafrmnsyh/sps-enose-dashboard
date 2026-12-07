import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enose_sps import loaders as L


def test_shapes_and_fs():
    nh = L.load_nh3h2()
    assert len(nh) == 35 and nh[0].X.shape == (1501, 10) and nh[0].fs == 1.0
    ex = L.load_explosives()
    assert len(ex) == 420 and ex[0].X.shape == (300, 6)
    st = L.load_staircase()
    assert len(st) == 99 and st[0].X.shape == (15, 30) and st[0].fs is None and abs(st[0].t[1] - st[0].t[0] - 0.2) < 1e-9


def test_pork_segments_keep_file_group():
    pk = L.load_pork()
    assert len(pk) == 540 and all(r.N == 60 for r in pk)
    seg = [r for r in pk if r.meta["rows_in_file"] == 120]
    assert len(seg) == 240 and all(r.meta["file"].startswith(("S010", "S090")) for r in seg)


def test_calibration_invalid_marked():
    cal = L.load_calibration()
    assert len(cal) == 419
    assert sum(not r.valid for r in cal) == 6   # modul: 6 berkas sensor tidak terbaca
    assert all(np.isfinite(r.t).all() for r in cal)
