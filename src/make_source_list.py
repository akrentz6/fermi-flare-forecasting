import sys

from pathlib import Path

from astropy.table import Table

VAR_INDEX_MIN = 21.67


def main(fits_path, out_path):
    t = Table.read(fits_path, hdu=1)
    names = [str(n).strip() for n in t["Source_Name"]]
    var = t["Variability_Index"]
    keep = [n.replace(" ", "_") for n, v in zip(names, var) if v > VAR_INDEX_MIN]


    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(keep) + "\n")
    print(f"{len(keep)} variable sources written to {out_file}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])