import requests, zipfile, shutil
from pathlib import Path

out = Path("data/paysim.csv")
out.parent.mkdir(exist_ok=True)
if not out.exists():
    archive = out.with_suffix(".zip")
    if not zipfile.is_zipfile(archive):
        with requests.get(
            "https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1",
            stream=True,
            timeout=120,
        ) as response:
            response.raise_for_status()
            with archive.open("wb") as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
    if not zipfile.is_zipfile(archive):
        raise SystemExit("Download PaySim from Kaggle and extract as data/paysim.csv")
    with zipfile.ZipFile(archive) as z:
        with (
            z.open(next(n for n in z.namelist() if n.endswith(".csv"))) as src,
            out.with_suffix(".tmp").open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    out.with_suffix(".tmp").replace(out)
print(out, out.stat().st_size, "bytes")
