"""Print the install file a reference profile declares (CIP-0011).

Usage: gp-scuderia pins gpy@1.16.0 > base-pins.txt
"""
import argparse

from ..paths import root
from ..references import load_profiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    a = ap.parse_args()
    profiles, _ = load_profiles()
    if a.profile not in profiles:
        raise SystemExit("unknown profile %s (choose from %s)" % (a.profile, ", ".join(sorted(profiles))))
    install = profiles[a.profile]["oracle"].get("install")
    if not install:
        raise SystemExit("profile %s declares no install file" % a.profile)
    print((root() / install).read_text(), end="")


if __name__ == "__main__":
    main()
