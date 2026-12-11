"""Download the UCI 'Water Treatment Plant' dataset (id 106, Bejar & Poch 1993, CC BY 4.0)."""
import hashlib
import io
import zipfile
from pathlib import Path

from net import SESSION

URL = "https://archive.ics.uci.edu/static/public/106/water+treatment+plant.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "uci_wtp"
SHA256 = {
    "water-treatment.data": "af2e632b370646ea9763b11aed54b30423f0c3b8a7fb1b7d23e1c922098a7a8a",
    "water-treatment.names": "bb932169a9680170fbba91b805e6fd5afd538af805cb29bbfdb3b1c308e962bb",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r = SESSION.get(URL, timeout=120)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(OUT)
    for name, sha in SHA256.items():
        ok = hashlib.sha256((OUT / name).read_bytes()).hexdigest() == sha
        print(f"{name}: sha256_ok={ok}")
        if not ok:
            raise ValueError(f"SHA-256 mismatch for {OUT / name}")


if __name__ == "__main__":
    main()
