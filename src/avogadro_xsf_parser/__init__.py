import argparse
import json
import sys
from pathlib import Path

from .xsf import xsf_to_cjson


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="?", default="en")
    ap.add_argument("--debug", action="store_true")

    ap.add_argument("--read", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("file_path", type=Path)

    args = ap.parse_args()
    if args.read:
        stdin_dict = json.load(sys.stdin)
        cjson = xsf_to_cjson(Path(stdin_dict["filename"]).resolve())
        print(json.dumps(cjson))
    else:
        msg = "Can not write to XSF yet!"
        raise ValueError(msg)
