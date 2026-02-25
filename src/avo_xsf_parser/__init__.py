import argparse


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", nargs="?", default="en")
    ap.add_argument("--debug", action="store_true")

    ap.add_argument("--read", action="store_true")
    ap.add_argument("--write", action="store_true")

    args = ap.parse_args()

    









