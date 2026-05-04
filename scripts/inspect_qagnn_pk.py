from __future__ import annotations

import argparse
import pickletools
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    path = Path(args.path)
    data = path.read_bytes()
    print(f"path: {path}")
    print(f"size_bytes: {len(data)}")
    for token in [b"adj", b"concepts", b"qmask", b"amask", b"cid2score"]:
        print(f"{token.decode()}: {data.count(token)}")
    print("first relevant pickle symbols:")
    shown = 0
    for op, arg, pos in pickletools.genops(data[:200000]):
        text = str(arg)
        if op.name in {"GLOBAL", "BINUNICODE", "SHORT_BINUNICODE"} and any(
            key in text.lower() for key in ["scipy", "numpy", "adj", "concept", "qmask", "amask", "cid2score"]
        ):
            print(pos, op.name, arg)
            shown += 1
            if shown >= 40:
                break


if __name__ == "__main__":
    main()
