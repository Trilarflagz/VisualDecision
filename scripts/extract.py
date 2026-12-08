"""Extract canonical choices from a generative condition's free answers."""
import argparse
from visualdecision.extract import extract


def main():
    """Write blinded extraction results in the public observation format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    extract(args.versions, args.run, args.out)


if __name__ == "__main__":
    main()
