"""Loader 8 dataset e-nose -> objek Recording seragam.

Prinsip: tidak ada koreksi diam-diam. Setiap anomali masuk ke Recording.flags / Recording.meta
dan dihitung di scripts/data_report.py.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = os.environ.get(
    "ENOSE_DATA", r"D:\Semester 5\1. Sistem Pengolahan Sinyal\Tugas\3\Datasets")

# ---- nama bahan kimia (pinyin pada nama berkas -> nama IUPAC), cocok dengan Gambar 5.3 modul
CHEM = {"anqi": "ammonia", "ben": "benzene", "bingtong": "acetone", "jiaben": "toluene",
        "jiaquan": "formaldehyde", "silvyixi": "tetrachloroethylene", "siqingfunan": "tetrahydrofuran",
        "yibingcun": "isopropanol", "yichun": "ethanol", "yiquan": "acetaldehyde", "yisuan": "acetic acid",
        "yisuanyizhi": "ethyl acetate", "zhengdingan": "n-butylamine", "zhengjiwan": "n-hexane"}
SENTINELS = (-5000.0, -2371.063)  # nilai "sensor tidak terbaca" yang ditemukan pada data calibration


@dataclass
class Recording:
    dataset: str
    name: str
    t: np.ndarray            # sumbu sampel [s] (staircase: tegangan pemanas [V])
    X: np.ndarray            # (N, C); NaN = tidak dicuplik / tidak valid
    channels: list
    fs: float | None         # Hz; None bila sumbu bukan waktu atau tak seragam
    label: object = None     # label kelas utama (str) atau None
    meta: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not any(f.startswith("INVALID") for f in self.flags)

    @property
    def N(self) -> int:
        return self.X.shape[0]


def _p(prefix: str) -> str:
    hit = glob.glob(os.path.join(ROOT, prefix + "*"))
    if not hit:
        raise FileNotFoundError(f"{prefix}* tidak ada di {ROOT} (set ENOSE_DATA)")
    return hit[0]


# ------------------------------------------------------------------ 1 beef
def load_beef() -> list[Recording]:
    f = glob.glob(os.path.join(_p("Dataset for electronic nose from various beef"), "*.xlsx"))[0]
    out = []
    for sh, df in pd.read_excel(f, sheet_name=None).items():
        ch = [c for c in df.columns if str(c).startswith("MQ")]
        cut = sh.split(".", 1)[1]
        r = Recording("beef", cut, df["Minute"].values.astype(float) * 60.0, df[ch].values.astype(float), ch, 1 / 60.0,
                      label=cut, meta=dict(group=cut, quality=df["Label"].values.astype(int), tvc=df["TVC"].values.astype(float)))
        out.append(r)
    return out


# ------------------------------------------------------------------ 2 pork
PORK_CH = ["MQ2", "MQ4", "MQ6", "MQ9", "MQ135", "MQ136", "MQ137", "MQ138", "Temp", "RH"]


def load_pork() -> list[Recording]:
    d = os.path.join(_p("The dataset for pork"), "Data_Pork_Adulteration")
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
        m = re.match(r"S(\d+)_(\d+)\.csv", os.path.basename(f))
        v = pd.read_csv(f, header=None).values.astype(float)
        pct, rep = int(m.group(1)), int(m.group(2))
        # file 120 baris (S010, S090): dibagi dua segmen 60 baris, grup CV tetap per berkas
        for k in range(len(v) // 60):
            seg = v[k * 60:(k + 1) * 60]
            nm = os.path.basename(f)[:-4] + (f"_seg{k}" if len(v) > 60 else "")
            r = Recording("pork", nm, np.arange(60) * 2.0, seg, PORK_CH, 0.5, label=f"S{pct:03d}",
                          meta=dict(group=rep, file=os.path.basename(f), pct_pork=pct, rep=rep, seg=k, rows_in_file=len(v)))
            if len(v) > 60:
                r.flags.append("NOTE: berkas 120 baris dipisah dua segmen @60 (fs asumsi 0.5 Hz)")
            out.append(r)
    return out


# ------------------------------------------------------------------ 3 nh3h2
def load_nh3h2() -> list[Recording]:
    d = pd.read_csv(os.path.join(_p("NH3H2"), "Private Dataset mix NH3H2.csv"))
    F = [f"feature {i}" for i in range(1, 11)]
    out = []
    for lab, g in d.groupby("Label"):
        a, b = float(g["Gas A"].iloc[0]), float(g["Gas B"].iloc[0])
        out.append(Recording("nh3h2", f"mix{lab:02d}", np.arange(len(g), dtype=float), g[F].values.astype(float), F, 1.0,
                             label=f"NH3={a:g},H2={b:g}", meta=dict(group=int(lab), nh3=a, h2=b)))
    return out


# ------------------------------------------------------------------ 4 explosives
def load_explosives() -> list[Recording]:
    import h5py
    b = os.path.join(_p("Mixed explosives"), "mixed_explosives_dataset")
    with h5py.File(os.path.join(b, "sensors_data_augmented.h5")) as h:
        S = h["dataset_1"][:]
    lab = open(os.path.join(b, "binary_labels_augmented.txt")).read().split()
    assert len(lab) == len(S)
    out = []
    for i in range(len(S)):
        r = Recording("explosives", f"expl_{i:03d}", np.arange(S.shape[2], dtype=float), S[i, 1:7, :].T.astype(float),
                      [f"MOX{k}" for k in range(1, 7)], 1.0, label=lab[i],
                      meta=dict(group=i // 3, temp=S[i, 0, :].astype(float)))  # i//3: bukti di scripts/data_report.py
        out.append(r)
    return out


# ------------------------------------------------------------------ 5 polymer array
def load_polymer() -> list[Recording]:
    f = glob.glob(os.path.join(_p("Multi-Task"), "*.xlsx"))[0]
    raw = pd.read_excel(f, header=None)
    ida = raw.iloc[0].ffill().tolist()
    sens = raw.iloc[1].tolist()
    ch = [f"IDA{str(a).split('#')[1].strip()}-S{str(s).split()[1]}" for a, s in zip(ida, sens)]
    X = raw.iloc[2:].astype(float).values
    r = Recording("polymer", "array", np.arange(len(X)) * 30.0, X, ch, 1 / 30.0, label=None, meta=dict(group=0))
    r.flags.append("NOTE: file tidak membawa label analit/konsentrasi")
    return [r]


# ------------------------------------------------------------------ 6 staircase
def load_staircase() -> list[Recording]:
    b = _p("Staircase")
    X = pd.read_excel(os.path.join(b, "data.xlsx"), header=None).values.astype(float)
    y = pd.read_excel(os.path.join(b, "label.xlsx"), header=None)[0].values.astype(int)
    V = np.round(np.arange(2.6, 5.4 + 1e-9, 0.2), 1)
    X = X.reshape(len(X), 30, 15).transpose(0, 2, 1)
    seen = {}
    out = []
    for i in range(len(X)):
        rep = seen.get(y[i], 0); seen[y[i]] = rep + 1
        out.append(Recording("staircase", f"ob_{i:02d}", V, X[i], [f"S{k}" for k in range(1, 31)], None,
                             label=f"odor{y[i]}", meta=dict(group=rep, rep=rep, axis="voltage_V")))
    return out


# ------------------------------------------------------------------ 7 calibration
CAL_ENV = ["env1", "env2", "env3", "env4", "env5", "env6", "env7"]
CAL_CH = CAL_ENV + [f"gas{k:02d}" for k in range(1, 40)]


def _cal_one(f: str):
    rows, ts = [], []
    for ln in open(f, encoding="utf-8", errors="ignore"):
        t = ln.split()
        if len(t) < 51:
            continue
        try:
            rows.append([float(z) for z in t[5:51]])
            h, m, s = (int(z) for z in t[3].split(":"))
            ts.append(h * 3600 + m * 60 + s)
        except ValueError:
            continue
    return np.array(rows), np.array(ts, float)


def load_calibration() -> list[Recording]:
    base = os.path.join(_p("Calibration chemicals"), "data", "dataset")
    out = []
    for f in sorted(glob.glob(os.path.join(base, "*", "*.txt"))):
        bn = os.path.basename(f)
        batch_dir = os.path.basename(os.path.dirname(f))
        m = re.match(r"(\d{8})-([a-z]+)-(\d+)-?ppm-(\d+)\.txt", bn)
        if not m:
            continue
        date, chem, ppm, rep = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        X, ts = _cal_one(f)
        t = np.unwrap(ts - ts[0] + 0.0) if len(ts) else ts
        t = t - t[0]
        r = Recording("calibration", bn[:-4], t, X, CAL_CH, 1.0, label=CHEM.get(chem, chem),
                      meta=dict(group=f"{CHEM.get(chem, chem)}_{ppm}", chem=CHEM.get(chem, chem), ppm=ppm, rep=rep, date=date,
                                batch=batch_dir, malformed_name=("-ppm-" in bn)))
        if ("-ppm-" in bn):
            r.flags.append("NOTE: nama berkas tak baku (50-ppm-4), diparse manual")
        if len(X) < 100:
            r.flags.append(f"INVALID: terlalu pendek (N={len(X)})")
        gas = X[:, 7:]
        bad = float(np.mean(gas <= -1000))          # sentinel "sensor tidak terbaca": -5000 atau -2371.063
        sat5 = float(np.mean(np.isclose(gas, -5000.0)))
        r.meta["frac_le_m1000"] = bad
        r.meta["frac_-5000"] = sat5
        if bad > 0.01:
            r.flags.append(f"INVALID: {bad * 100:.1f}% nilai gas <= -1000 (sensor tidak terbaca)")
        elif bad > 0:
            r.flags.append(f"NOTE: {bad * 100:.2f}% nilai gas <= -1000 (dropout singkat)")
        # kanal mati (konstan sentinel) -> NaN, daftar disimpan
        dead = [CAL_CH[c] for c in range(X.shape[1]) if np.isclose(X[:, c], X[0, c]).all() and X[0, c] <= -1000]
        if dead:
            r.meta["dead_channels"] = dead
        out.append(r)
    return out


# ------------------------------------------------------------------ 8 fruit & vegetable
def load_fruit() -> tuple[list[Recording], dict]:
    base = os.path.join(_p("MOS-Based"), "Dataset")
    rows, info = [], dict(label_imputed=0, total=0)
    for f in glob.glob(os.path.join(base, "*", "*", "*.csv")):
        com = os.path.basename(os.path.dirname(f)).lower()
        kind = os.path.basename(os.path.dirname(os.path.dirname(f)))
        sen = os.path.basename(f).split("-")[0].upper()
        t = pd.read_csv(f, encoding="utf-8-sig")
        if "level" in t.columns:
            t = t.rename(columns={"level": "label"})
        if "label" not in t.columns:
            t["label"] = np.nan
        sp = t["value"].astype(str).str.split(":", n=1, expand=True)
        vals = sp[1].str.split(",", expand=True).apply(pd.to_numeric, errors="coerce")
        num = sp[0].str.extract(r"(\d+)")[0].fillna("0")
        tm = pd.to_datetime(t["created_at"], utc=True, errors="coerce")
        for j in range(vals.shape[1]):
            nm = f"{sen}_{j + 1}" if vals.shape[1] > 1 else sen
            rows.append(pd.DataFrame({"item": com + num, "com": com, "kind": kind, "time": tm, "label": t["label"], "ch": nm, "v": vals[j]}))
    A = pd.concat(rows).dropna(subset=["time", "v"]).sort_values("time")
    A["label"] = A["label"].astype("object")
    info["total"] = len(A)
    lab = A.dropna(subset=["label"])[["item", "time", "label"]].drop_duplicates(["item", "time"])
    nolab = A["label"].isna()
    A2 = pd.merge_asof(A.drop(columns="label"), lab, on="time", by="item", direction="nearest", tolerance=pd.Timedelta("6h"))
    info["label_imputed"] = int(nolab.sum())
    info["label_unresolved"] = int(A2["label"].isna().sum())
    A2 = A2.dropna(subset=["label"])
    chans = sorted(A2["ch"].unique())
    out = []
    for (item, state), g in A2.groupby(["item", "label"]):
        g = g.assign(_ns=g["time"].astype("int64"))  # kunci integer, hindari beda tz/dtype
        tt = np.sort(g["_ns"].unique())
        sec = (tt - tt[0]) / 1e9
        X = np.full((len(tt), len(chans)), np.nan)
        ti = {z: i for i, z in enumerate(tt)}
        ci = {c: i for i, c in enumerate(chans)}
        for z, c, v in zip(g["_ns"], g["ch"], g["v"]):
            X[ti[z], ci[c]] = v
        t0 = pd.Timestamp(tt[0], tz="UTC")
        r = Recording("fruit", f"{item}_{state}", sec, X, chans, None, label=str(state),
                      meta=dict(group=item, commodity=g["com"].iloc[0], kind=g["kind"].iloc[0], t0=str(t0)))
        r.flags.append("NOTE: cuplikan tidak seragam; jangan DFT langsung")
        out.append(r)
    return out, info


LOADERS = dict(beef=load_beef, pork=load_pork, nh3h2=load_nh3h2, explosives=load_explosives, polymer=load_polymer,
               staircase=load_staircase, calibration=load_calibration, fruit=lambda: load_fruit()[0])


def load(name: str) -> list[Recording]:
    return LOADERS[name]()
