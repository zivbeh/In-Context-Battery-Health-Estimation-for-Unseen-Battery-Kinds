"""Derive current/voltage clips and reference SoH from RWTH EVERLASTING's local raw CSVs.

The source Metadata.pdf describes a 1.02 A full-discharge capacity check and
regular 1.02 A charging to 4.05 V followed by power-based driving. No event
identifiers are published. This reader uses the documented waveform signatures.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from battery_icl.clips import spread_evenly
from battery_icl.standardize import health_at
from expand_one_query_archives import digest


def read_trace(path, member, scratch):
    with ZipFile(path) as outer, ZipFile(BytesIO(outer.read(member))) as inner:
        name, = [n for n in inner.namelist() if n.lower().endswith(".csv")]
        types = {"Time": pa.timestamp("us"), "Current": pa.float32(), "Voltage": pa.float32()}
        options = dict(read_options=csv.ReadOptions(use_threads=False, block_size=2**23),
                       convert_options=csv.ConvertOptions(include_columns=list(types), column_types=types))
        if inner.getinfo(name).compress_type == 9:
            # Python's zipfile supports ordinary Deflate but not Deflate64. The
            # larger RWTH cell CSVs use Deflate64; stream them with Info-ZIP.
            with NamedTemporaryFile(suffix=".zip", dir=scratch, delete=False) as temp:
                nested = Path(temp.name)
                inner.fp.seek(0)
                temp.write(inner.fp.getbuffer())
            try:
                with subprocess.Popen(["unzip","-p",str(nested),name], stdout=subprocess.PIPE) as decoder:
                    table = csv.read_csv(decoder.stdout, **options)
                    if decoder.wait() != 0:
                        raise RuntimeError(f"Deflate64 extraction failed for {member}")
            finally:
                nested.unlink()
        else:
            with inner.open(name) as stream:
                table = csv.read_csv(stream, **options)
    time_us = table["Time"].to_numpy().astype("datetime64[us]").view("int64")
    t = (time_us - time_us[0]) / 1e6
    i, v = (table[key].to_numpy() for key in ("Current", "Voltage"))
    valid = np.isfinite(i) & np.isfinite(v)
    if not valid.all():
        t, i, v = t[valid], i[valid], v[valid]
    if (np.diff(t) <= 0).any():
        order = np.argsort(t, kind="stable")
        take = order[np.r_[True, np.diff(t[order]) > 0]]
        t, i, v = t[take], i[take], v[take]
    return t, i, v


def cc_runs(t, i, target):
    mask = np.abs(i - target) <= 0.05
    gaps = np.diff(t) > 60
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1] | gaps])
    ends = np.flatnonzero(mask & np.r_[~mask[1:] | gaps, True])
    keep = t[ends] - t[starts] >= 20 * 60
    return starts[keep], ends[keep]


def reference_discharges(t, i, v):
    out = []
    for a, b in zip(*cc_runs(t, i, -1.02), strict=True):
        before = np.searchsorted(t, t[a] - 3600)
        if (a == before or np.max(v[before:a]) < 4.16 or v[a] < 3.95 or
                v[b] > 2.72 or t[b] - t[a] < 3600):
            continue
        ah = -np.trapezoid(i[a:b+1], t[a:b+1]) / 3600
        if 0.8 <= ah <= 3.8:
            out.append(dict(time_s=float((t[b]+t[a])/2), capacity_ah=float(ah),
                            start_s=float(t[a]), end_s=float(t[b]), v_start=float(v[a]), v_end=float(v[b])))
    return pd.DataFrame(out)


def regular_clips(t, i, v, refs):
    signals, midpoints, categories = [], [], []
    starts, ends = cc_runs(t, i, 1.02)
    for j, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if not 4.035 <= v[b] <= 4.065:
            continue
        # Ordinary CC charges stop rising at 4.05 V. Diagnostic charges reach 4.2 V.
        # Their CC segment goes past 4.05 unless an interruption splits it; check the
        # next few minutes for continued rise before admitting this regular cycle.
        after = np.searchsorted(t, t[b]+300, side="right")
        if np.max(v[b:after]) > 4.09:
            continue
        next_start = int(starts[j+1]) if j+1 < len(starts) else len(t)
        stop = min(next_start, np.searchsorted(t, t[b] + 8*3600))
        gaps = np.flatnonzero(np.diff(t[b:stop]) > 300)
        if len(gaps):
            stop = b + int(gaps[0]) + 1
        # Start each charge/discharge block on its own grid; the two sets can never overlap.
        md = np.flatnonzero(i[b+1:stop] < -0.2)
        blocks = [("charge", a, b+1)]
        if len(md):
            blocks.append(("drive", b+1+int(md[0]), stop))
        for kind, low, high in blocks:
            if high-low < 2:
                continue
            count = int((t[high-1]-t[low]) // 1800)
            if not count:
                continue
            fine = t[low] + np.arange(count*1800)
            currents = np.interp(fine, t[low:high], i[low:high]).reshape(count,180,10).mean(axis=2)
            voltage = np.interp(fine, t[low:high], v[low:high]).reshape(count,180,10).mean(axis=2)
            if kind == "drive":
                bins = currents.reshape(-1,6,30)
                dynamic = (np.abs(np.diff(bins,axis=2)) > 0.12).sum(axis=2) >= 4
                eligible = dynamic.all(axis=1) & (currents.mean(axis=1) < -0.15)
            else:
                eligible = np.ones(count, dtype=bool)
            middle = t[low]+900+1800*np.arange(count)
            eligible &= (middle >= refs.time_s.iloc[0]) & (middle <= refs.time_s.iloc[-1])
            if eligible.any():
                signals.append(np.stack((currents[eligible]/3.4, (voltage[eligible]-2.65)/1.55), axis=1)
                               .astype(np.float32))
                midpoints.extend(middle[eligible])
                categories.extend([kind]*eligible.sum())
    if not signals:
        return None
    times = np.asarray(midpoints)
    sort = np.argsort(times)
    if np.any(np.diff(times[sort]) < 1799):
        raise ValueError("Overlapping regular-operation clips")
    return np.concatenate(signals)[sort], times[sort], np.asarray(categories)[sort]


def process(job):
    path, member, source_crc, folder, cap = job
    cell = Path(member).stem
    result = folder / f"{cell}.npz"
    meta = folder / f"{cell}.json"
    if meta.exists():
        cached = json.loads(meta.read_text())
        if (cached.get("source_crc32") == source_crc and cached.get("cap") == cap
                and (result.exists() or "excluded" in cached)):
            return
    t, i, v = read_trace(path, member, folder)
    refs = reference_discharges(t, i, v)
    info = dict(cell=cell, references=refs.to_dict("records"), samples=len(t), cap=cap, source_crc32=source_crc)
    clips = regular_clips(t, i, v, refs) if len(refs) >= 2 else None
    if clips is None:
        info["excluded"] = "No bracketed regular-operation clips with two qualifying full-discharge diagnostics."
    else:
        x, times, kinds = clips
        ix = spread_evenly(len(times), cap)
        q = health_at(refs, times[ix]).astype(np.float32)
        pending = result.with_suffix(".pending.npz")
        np.savez_compressed(pending, clips=x[ix], time_s=times[ix], health=q, cell=np.repeat(cell,len(ix)))
        pending.replace(result)
        info.update(candidate_clips=len(times), retained=len(ix), retained_drive=int((kinds[ix]=="drive").sum()),
                    retained_charge=int((kinds[ix]=="charge").sum()))
    meta.write_text(json.dumps(info,indent=2))
    print(cell, len(refs), "diagnostics,", info.get("retained",0), "clips",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/five_seed_sources/rwth"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cap", type=int, default=500)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as outer:
        members = sorted(m for m in outer.namelist() if m.startswith("data/Everlast_") and m.endswith(".zip"))
        checksums = {m:outer.getinfo(m).CRC for m in members}
    if len(members) != 28:
        raise ValueError("Expected the 28 published cell files in the RWTH source archive")
    jobs = [(args.archive,m,checksums[m],args.output,args.cap) for m in members]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process, jobs, chunksize=1))
    parts, records, references = [], [], []
    for m in members:
        info = json.loads((args.output/(Path(m).stem+".json")).read_text())
        references.extend({"cell":info["cell"], **ref} for ref in info.pop("references"))
        records.append(info)
        path = args.output / (Path(m).stem+".npz")
        if "excluded" not in info:
            with np.load(path,allow_pickle=False) as data:
                parts.append(dict(data))
    np.savez_compressed(args.output/"rwth.npz", **{key:np.concatenate([p[key] for p in parts]) for key in parts[0]})
    pd.DataFrame(references).to_csv(args.output/"references.csv",index=False)
    pd.DataFrame(records).to_csv(args.output/"processed_cells.csv",index=False)
    provenance = dict(source="Jöst et al., EVERLASTING drive-cycle test, DOI 10.18154/RWTH-2021-02814",
                      source_sha256=digest(args.archive), cell_archives=len(members), observed_references=len(references),
                      clip_cap_per_cell=args.cap, signals="Six five-minute averages per channel downstream; "
                      "source voltage normalized from 2.65 to 4.20 V; charge-positive current divided by 3.4 Ah.",
                      diagnostics="At least 1h in −1.02 ±0.05 A, raw gaps ≤60 s, prior full charge ≥4.16 V, "
                      "start ≥3.95 V, end ≤2.72 V, 0.8–3.8 Ah signed integral of actual measured discharge. "
                      "Diagnostic center defines the observation time. Interpolate only between diagnostics.",
                      usage="Selected ordinary 1.02 A CC charges terminating at 4.035–4.065 V, plus subsequent "
                      "drive windows showing current variation in each 5-minute segment. One-second interpolation "
                      "followed by ten-second averaging, no overlapping 30-min clips or cross-gap interpolation.")
    (args.output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    main()
