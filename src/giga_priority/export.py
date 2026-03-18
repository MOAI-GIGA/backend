from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

from .indices import (
    build_climate_index_schools_v2,
    build_social_index_schools,
    build_access_index_schools,
)
from .scenarios import (
    scenario_to_weight_payload,
    build_priority_score_from_weights,
    generate_priority_scenarios,
)
from .utils import scenario_name_for_export


def compute_school_priority_for_scenario(
    df_schools: pd.DataFrame,
    scenario: dict,
) -> pd.DataFrame:
    weight_payload = scenario_to_weight_payload(scenario)

    df = build_climate_index_schools_v2(
        df_schools,
        weights=weight_payload["climate_weights"]
    )
    df = build_social_index_schools(
        df,
        weights=weight_payload["social_weights"]
    )
    df = build_access_index_schools(
        df,
        weights=weight_payload["access_weights"]
    )

    df["PRIORITY_IDX"] = build_priority_score_from_weights(
        df,
        clim_col="CLIM_IDX",
        social_col="SOCIAL_IDX",
        access_col="ACCESS_IDX",
        top_weights=weight_payload["top_weights"],
    )
    return df


def export_school_priority_scenarios(
    *,
    df_schools_nc: pd.DataFrame,
    out_csv_dir: Path,
    out_geojson_dir: Path,
    include_all_medium_internal: bool = True,
    allow_all_low_others: bool = True,
    include_full_full_balanced: bool = True,
    max_scenarios: int | None = None,
    print_each: bool = True,
) -> pd.DataFrame:
    out_csv_dir.mkdir(parents=True, exist_ok=True)
    out_geojson_dir.mkdir(parents=True, exist_ok=True)

    scenarios = generate_priority_scenarios(
        include_all_medium_internal=bool(include_all_medium_internal),
        allow_all_low_others=bool(allow_all_low_others),
        include_full_full_balanced=bool(include_full_full_balanced),
    )

    if max_scenarios is not None:
        scenarios = scenarios[:int(max_scenarios)]

    required_cols = [
        "school_id_giga",
        "school_name",
        "education_level",
        "latitude",
        "longitude",
        "x_utm",
        "y_utm",
        "admin2_id_moai",
        "electricity_availability",
        "connectivity",
    ]

    missing = [c for c in required_cols if c not in df_schools_nc.columns]
    if missing:
        raise KeyError(f"Faltan columnas requeridas en df_schools_nc: {missing}")

    rows = []
    n_ok = 0
    n_err = 0

    if print_each:
        print(f"Escenarios a exportar: {len(scenarios)}")

    for i, scenario in enumerate(scenarios, start=1):
        scenario_name = scenario["scenario_name"]
        export_name = scenario_name_for_export(scenario_name)

        csv_fp = out_csv_dir / f"{export_name}.csv"
        geojson_fp = out_geojson_dir / f"{export_name}.geojson"

        if print_each:
            print(f"[{i}/{len(scenarios)}] {export_name}")

        try:
            df_scored = compute_school_priority_for_scenario(
                df_schools=df_schools_nc,
                scenario=scenario,
            )

            priority_int = (
                pd.to_numeric(df_scored["PRIORITY_IDX"], errors="coerce")
                .fillna(0.0)
                .clip(0.0, 1.0)
            )
            priority_int = np.rint(priority_int * 100).astype(int)

            df_export = df_scored[
                [
                    "school_id_giga",
                    "school_name",
                    "education_level",
                    "latitude",
                    "longitude",
                    "x_utm",
                    "y_utm",
                    "admin2_id_moai",
                    "electricity_availability",
                    "connectivity",
                ]
            ].copy()

            df_export["PRIORITY_IDX"] = priority_int

            df_export.to_csv(csv_fp, index=False)

            gdf_wgs = gpd.GeoDataFrame(
                df_export.copy(),
                geometry=gpd.points_from_xy(df_export["longitude"], df_export["latitude"]),
                crs="EPSG:4326"
            )
            gdf_wgs.to_file(geojson_fp, driver="GeoJSON")

            rows.append({
                "scenario_name_original": scenario_name,
                "export_name": export_name,
                "dominant_group": scenario["dominant_group"],
                "csv_path": str(csv_fp),
                "geojson_path": str(geojson_fp),
                "n_rows_csv": int(len(df_export)),
                "n_rows_geojson": int(len(gdf_wgs)),
                "priority_min": int(df_export["PRIORITY_IDX"].min()),
                "priority_max": int(df_export["PRIORITY_IDX"].max()),
                "status": "ok",
            })
            n_ok += 1

        except Exception as e:
            rows.append({
                "scenario_name_original": scenario_name,
                "export_name": export_name,
                "dominant_group": scenario.get("dominant_group", None),
                "csv_path": str(csv_fp),
                "geojson_path": str(geojson_fp),
                "n_rows_csv": None,
                "n_rows_geojson": None,
                "priority_min": None,
                "priority_max": None,
                "status": f"error: {e}",
            })
            n_err += 1
            print(f"[ERROR] {export_name} -> {e}")

    df_log = pd.DataFrame(rows)
    df_log.to_csv((out_csv_dir.parent / "export_log_school_priority.csv"), index=False)

    print("===================================")
    print(f"OUT_CSV    : {out_csv_dir}")
    print(f"OUT_GEOJSON: {out_geojson_dir}")
    print(f"Escenarios OK   : {n_ok}")
    print(f"Escenarios error: {n_err}")
    print("===================================")

    return df_log