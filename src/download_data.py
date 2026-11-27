"""Télécharge le dataset UCI Air Quality dans data/raw/."""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Téléchargement depuis {URL} ...")
    with urlopen(URL) as response:
        data = response.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(RAW_DIR)
    print("Fichiers extraits :")
    for f in sorted(RAW_DIR.iterdir()):
        print(" -", f.name, f"({f.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()