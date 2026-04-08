import argparse

from lmx2pianoroll.io_utils import process_csv_file

def main():
    parser = argparse.ArgumentParser(
        description="OMR metadata .csv into piano roll tensors"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True, help='Pipeline modes')

    # mode 1: clean csv
    clean_parser = subparsers.add_parser("clean", help="Clean OMR metadata .csv and save output")
    clean_parser.add_argument("-i", "--in_path", type=str, required=True, help="Path to OMR metadata .csv")
    clean_parser.add_argument("-o", "--out_path", type=str, required=True, help="Path to save cleaned .csv")

    # mode 2: convert into piano roll
    convert_parser = subparsers.add_parser("convert", help="Convert cleaned CSV to 3D piano roll tensors")
    convert_parser.add_argument("-i", "--in_path", type=str, required=True, help="Path to cleaned .csv")

    args = parser.parse_args()

    if args.mode == "clean":
        print(f"Starting CSV cleanup: {args.in_path} -> {args.out_path}")
        process_csv_file(args.in_path, args.out_path)
        print("Cleanup complete.")

    elif args.mode == "convert":
        print(f"Initializing piano roll generation from: {args.csv_path}")
        #TODO: "batch convert functionality"
        print("Tensor generation logic goes here.")


if __name__ == "__main__":
    main()
