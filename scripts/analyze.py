"""Recompute the VisualDecision paper tables from the per-item statistics bundle."""

import argparse
from pathlib import Path

from visualdecision.analysis import analyze


def main():
    """Write aggregate CSV tables for the conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, metavar='DIR', type=Path)
    parser.add_argument('--out', required=True, metavar='DIR', type=Path)
    parser.add_argument('--draws', type=int, default=2000, help='number of stored bootstrap draws (default: 2000)')
    args = parser.parse_args()
    analyze(args.bundle, args.out, draws=args.draws)


if __name__ == '__main__':
    main()
