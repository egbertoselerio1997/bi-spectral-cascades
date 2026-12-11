# scripts

| Script | Purpose |
| --- | --- |
| `get_uci_wtp.py` | downloads the UCI Water Treatment Plant archive into `data/raw/uci_wtp` and checks the SHA-256 digests |
| `get_ismailia.py` | downloads the Ismailia files through the Mendeley Data public API into `data/raw/ismailia` and checks the published digests |
| `net.py` | HTTP session that uses the operating-system certificate store |

Run the scripts from the repository root, for example `uv run python scripts/get_ismailia.py`.
