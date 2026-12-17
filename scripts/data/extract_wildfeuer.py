"""Reduce the Wildfeuer et al. (2023) TUM ageing study (Sony/Murata US18650 VTC5A, 2.5 Ah, mediaTUM
10.14459/2023MP1713382, CC BY 4.0) to one row per measurement file.

    python scripts/data/extract_wildfeuer.py [--workers 8]

Only the cyclically aged cells are read (folders CU_Cyclic and CYC_Cyclic): calendar cells pass no charge. Each file
(a check-up CU### or a cycling block Cyc##, about 3 MB of MATLAB data) is read from the Hugging Face mirror
bsebench-org/tum-wildfeuer-vtc5a-aging-2023-raw into memory. Per file: the cell's internal ID, the file's type and
number, the charge counted in and out, and the largest charge removed in one continuous discharge (the capacity
measurement in a check-up). Output: data/wildfeuer/files.parquet and the corrected cell overview.
"""

import argparse
import io
import json
import re
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

REPO = "bsebench-org/tum-wildfeuer-vtc5a-aging-2023-raw"
MIRROR = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
OUT = Path(__file__).resolve().parents[2] / "data" / "wildfeuer"


def file_list() -> list[str]:
    out, url = [], f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"
    while url:
        response = urllib.request.urlopen(url, timeout=120)
        out += json.load(response)
        link, url = response.headers.get("Link"), None
        if link and 'rel="next"' in link:
            url = link.split(";")[0].strip("<>")
    return [x["path"] for x in out if x["type"] == "file" and x["path"].endswith(".mat")
            and ("/CU_Cyclic/" in x["path"] or "/CYC_Cyclic/" in x["path"])]


def one_file(path: str) -> dict:
    name = Path(path).name
    row = {"path": path, "cell": re.search(r"BW-VTC-(\d+)", name).group(1)}
    if "/CU_Cyclic/" in path:
        row.update(part="CU", number=int(re.search(r"/CU(\d+)", path).group(1)))
    else:
        row.update(part="CYC", number=int(re.search(r"/Cyc(\d+)/", path).group(1)))
    for attempt in range(4):
        try:
            raw = urllib.request.urlopen(MIRROR + path, timeout=300).read()
            break
        except Exception as error:
            if attempt == 3:
                return dict(row, error=str(error))
    d = scipy.io.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)["Dataset"]
    hours, current = np.asarray(d.Time, float).ravel(), np.asarray(d.I, float).ravel()
    dt = np.clip(np.diff(hours), 0, 1 / 60)              # gaps over a minute are pauses
    i_mid = (current[1:] + current[:-1]) / 2
    discharging = i_mid < -0.05
    segment = np.cumsum(np.r_[0, np.diff(discharging.astype(int)) != 0])
    out = pd.Series(np.where(discharging, -i_mid * dt, 0.0)).groupby(segment).sum()
    voltage = np.asarray(d.U, float).ravel()
    return dict(row, ah_in=float((np.clip(i_mid, 0, None) * dt).sum()),
                ah_out=float((np.clip(-i_mid, 0, None) * dt).sum()), hours=float(hours[-1] - hours[0]),
                largest_discharge_ah=float(out.max()) if len(out) else 0.0,
                v_min=float(np.nanmin(voltage)), v_max=float(np.nanmax(voltage)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    overview = urllib.request.urlopen(MIRROR + "source/m1734374/bawaii_cell_overview_publication_corrected.xlsx").read()
    pd.read_excel(io.BytesIO(overview)).to_csv(OUT / "overview.csv", index=False)
    paths = file_list()
    print(len(paths), "files", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(one_file, paths, chunksize=4), 1):
            rows.append(row)
            if i % 200 == 0:
                print(f"{i}/{len(paths)}", flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "files.parquet", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
