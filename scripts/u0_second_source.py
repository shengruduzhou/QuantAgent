#!/usr/bin/env python3
"""A second source for prices, turnover, factors and Shanghai's ST flags (ENG_DATA34).

  fetch --allow-network   the four pinned collections, sha256 verified, unpacked under <u0>/second_source
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from quantagent.config.paths import quant_paths  # noqa: E402
from quantagent.data.ashare import second_source as ss  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120)


def cmd_fetch(args: argparse.Namespace) -> int:
    if not args.allow_network:
        raise SystemExit("fetch needs --allow-network")
    raw, manifest = args.root / "raw", {}
    for name, pinned in ss.FILES.items():
        outcome = ss.fetch_file(raw / name, pinned, _open)
        manifest[name] = {"url": pinned.url, "sha256": pinned.sha256, "bytes": pinned.size}
        print(name, outcome, flush=True)
    # jx's financial statements come in a binary format of their own that nothing here reads
    for archive, folder, leave in (("inv/qlib_bin.tar.gz", "inv", ""), ("jx/cn_data.zip", "jx", "cn_data/financial/")):
        into = args.root / "unpacked" / folder
        if not into.exists():
            print(folder, "files unpacked:", ss.unpack(raw / archive, into, leave), flush=True)
    (args.root / "manifest.json").write_text(json.dumps({"retrieved_at": _now(), "files": manifest}, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=quant_paths().data_root / "u0/second_source")
    sub = parser.add_subparsers(dest="cmd", required=True)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--allow-network", action="store_true")
    fetch.set_defaults(func=cmd_fetch)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
