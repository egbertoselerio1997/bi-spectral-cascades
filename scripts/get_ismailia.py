"""Acquire the Ismailia STP daily monitoring dataset (Mendeley Data 10.17632/bzppxc3ddx.1, CC BY 4.0)."""
import hashlib
from pathlib import Path

from net import SESSION

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ismailia"
API = "https://data.mendeley.com/public-api/datasets/bzppxc3ddx"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    response = SESSION.get(API, timeout=60)
    response.raise_for_status()
    meta = response.json()
    for f in meta["files"]:
        dest = OUT / f["filename"]
        if not dest.exists():
            response = SESSION.get(f["content_details"]["download_url"], timeout=300)
            response.raise_for_status()
            dest.write_bytes(response.content)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        ok = digest == f["content_details"]["sha256_hash"]
        print(f"{dest.name}: {dest.stat().st_size} bytes sha256_ok={ok}")
        if not ok:
            raise ValueError(f"SHA-256 mismatch for {dest}")


if __name__ == "__main__":
    main()
