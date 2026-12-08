"""Collect per-repeat observations for one VisualDecision condition."""
import argparse
from visualdecision.profiles import PROFILES
from visualdecision.run import run


def main():
    """Run a condition against a closed-choice JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", required=True)
    parser.add_argument("--images", required=True, help="Directory containing the image files")
    parser.add_argument("--condition", choices=PROFILES, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
