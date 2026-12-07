"""Tahap 1: muat 8 dataset, hitung statistik dan data tidak valid, cocokkan dengan Tabel 1.1 modul.
Output: results/tables/data_report.csv + results/tables/data_report.json + cetak ke layar."""
import json, os, sys, collections, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from enose_sps import loaders as L  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "tables"); os.makedirs(OUT, exist_ok=True)

# Tabel 1.1 modul: (rekaman, N median, Ts s, jumlah kanal)
DOC = dict(beef=(12, 2220, 60, 11), pork=(420, 60, 2, 8 + 2), nh3h2=(35, 1501, 1, 10), explosives=(420, 300, 1, 6),
           polymer=(1, 3800, 30, 56), staircase=(99, 15, 0.2, 30), calibration=(418, 1454, 1, 39 + 7), fruit=(276, 59, None, None))


def summarize(name, recs, extra=None):
    N = [r.N for r in recs]
    chans = {len(r.channels) for r in recs}
    inval = [r for r in recs if not r.valid]
    notes = collections.Counter(f.split(":")[0] for r in recs for f in r.flags)
    dts = np.concatenate([np.diff(r.t) for r in recs if r.N > 2]) if name not in ("staircase",) else np.array([0.2])
    nan = float(np.mean([np.isnan(r.X).mean() for r in recs]))
    row = dict(dataset=name, n_rec=len(recs), N_median=int(np.median(N)), N_min=min(N), N_max=max(N), channels=sorted(chans)[0] if len(chans) == 1 else str(sorted(chans)),
               Ts_median_s=float(np.median(dts)), Ts_std_s=float(np.std(dts)), nan_frac=round(nan, 4), n_invalid=len(inval),
               invalid_names=";".join(r.name for r in inval)[:300], n_classes=len({r.label for r in recs if r.label is not None}),
               groups=len({r.meta.get("group") for r in recs}))
    d = DOC[name]
    row["doc_rec"], row["doc_N"], row["doc_Ts"], row["doc_ch"] = d
    if extra: row.update(extra)
    return row


rows = []
for name in L.LOADERS:
    t0 = time.time()
    if name == "fruit":
        recs, info = L.load_fruit(); extra = {f"fruit_{k}": v for k, v in info.items()}
    else:
        recs, extra = L.load(name), None
    rows.append(summarize(name, recs, extra))
    print(f"[{name}] {len(recs)} rekaman, {time.time() - t0:.1f}s", flush=True)

    if name == "calibration":
        cal = recs
    if name == "explosives":
        ex = recs

# --- rincian calibration: batch, saturasi, dropout, sample-and-hold, kanal mati
df = pd.DataFrame([dict(name=r.name, chem=r.meta["chem"], ppm=r.meta["ppm"], batch=r.meta["batch"], date=r.meta["date"], N=r.N,
                        sat5000=r.meta.get("frac_-5000", 0.0), fle=r.meta.get("frac_le_m1000", 0.0), invalid=not r.valid,
                        frac_le_m1000=r.meta.get("frac_le_m1000", 0.0), dead=len(r.meta.get("dead_channels", []))) for r in cal])
cal_info = dict(n_files=len(df), n_invalid=int(df.invalid.sum()), n_files_gt1pct_le_m1000=int((df.frac_le_m1000 > .01).sum()),
                n_files_with_5000=int((df.sat5000 > 0).sum()), n_short=int((df.N < 100).sum()), per_batch=df.groupby("batch").size().to_dict(),
                n_chem=df.chem.nunique(), chems=sorted(df.chem.unique()), ppm=sorted(df.ppm.unique().tolist()))
# sample-and-hold: pasangan berurutan identik pada kanal gas valid
sh = []
for r in cal:
    x = r.X[:, 7:]; x = x[:, ~np.all(x <= -1000, axis=0)]
    if len(x) > 1: sh.append(np.mean(np.all(np.diff(x, axis=0) == 0, axis=1)))
cal_info["sample_hold_frac_rows_all_channels_equal"] = round(float(np.mean(sh)), 3)
cal_info["note_gas_channels_found"] = len(L.CAL_CH) - 7
df.to_csv(os.path.join(OUT, "calibration_files.csv"), index=False)

# --- explosives: bukti struktur triplet (augmentasi)
lab = [r.label for r in ex]; X = np.stack([r.X for r in ex])
c_in = np.mean([np.corrcoef(X[i].ravel(), X[i + 1].ravel())[0, 1] for i in range(0, 417, 3)])
c_out = np.mean([np.corrcoef(X[i].ravel(), X[i + 3].ravel())[0, 1] for i in range(0, 417, 3)])
ex_info = dict(n=len(ex), labels=dict(collections.Counter(lab)), triplet_label_consistent=all(len(set(lab[i:i + 3])) == 1 for i in range(0, 420, 3)),
               corr_within_triplet=round(float(c_in), 4), corr_between_neighbour_triplets=round(float(c_out), 4),
               n_original_assumed=140, zero_frac=float(np.mean(X == 0)))

res = dict(table=rows, calibration=cal_info, explosives=ex_info)
json.dump(res, open(os.path.join(OUT, "data_report.json"), "w"), indent=1, default=str)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "data_report.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(rows).drop(columns=["invalid_names"]).to_string(index=False))
print("\nCALIBRATION", json.dumps(cal_info, indent=1, default=str)); print("\nEXPLOSIVES", json.dumps(ex_info, indent=1))
print("\nCEK SILANG DENGAN MODUL (Tabel 1.1):")
for r in rows:
    d = (r["doc_rec"], r["doc_N"], r["doc_ch"])
    got = (r["n_rec"], r["N_median"], r["channels"])
    print(f"  {r['dataset']:11s} modul rekaman/N/kanal={d}  hasil={got}  {'OK' if d == got else 'BEDA'}")
