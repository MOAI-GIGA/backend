from pathlib import Path
import pandas as pd
import time
start = time.time()


from giga_priority.export import export_school_priority_scenarios


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FP = BASE_DIR / "data" / "processed" / "schools_master.csv"
OUT_CSV = BASE_DIR / "data" / "outputs" / "school_priority_csv"
OUT_GEOJSON = BASE_DIR / "data" / "outputs" / "school_priority_geojson"


def load_and_filter_schools(input_fp: Path) -> pd.DataFrame:
    """
    Load full school table and keep only schools with connectivity == 'No'.
    """
    df = pd.read_csv(input_fp)

    if "connectivity" not in df.columns:
        raise KeyError("Input CSV must contain column 'connectivity'")

    mask_nc = (
        df["connectivity"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("no")
    )

    df_nc = df.loc[mask_nc].copy()

    print(f"Total schools loaded: {len(df):,}")
    print(f"Schools with connectivity == 'No': {len(df_nc):,}")

    return df_nc


def main():
    df_schools_nc = load_and_filter_schools(INPUT_FP)

    export_school_priority_scenarios(
        df_schools_nc=df_schools_nc,
        out_csv_dir=OUT_CSV,
        out_geojson_dir=OUT_GEOJSON,
        include_all_medium_internal=True,
        allow_all_low_others=True,
        include_full_full_balanced=True,
        max_scenarios=3,
        print_each=True,
    )


if __name__ == "__main__":
    main()


print(f"Elapsed time: {time.time() - start:.2f} seconds")