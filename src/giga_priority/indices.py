from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from .scaling import robust_minmax

def _safe_col(df: pd.DataFrame, col: str, valid_mask: pd.Series, fill: float = 0.0) -> pd.Series:
    """
    Return a float Series aligned to df.index:
    - valid rows -> df[col] (float), NaN replaced with fill
    - invalid rows -> NaN
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if col not in df.columns:
        raise KeyError(f"Missing required column: {col}")
    v = df.loc[valid_mask, col].astype(float).fillna(fill)
    out.loc[valid_mask] = v.values
    return out

def _merge_weights(default: Dict[str, Any], custom: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge nested dicts: custom overrides defaults; nested keys merge."""
    if custom is None:
        return default
    merged = {**default}
    for k, v in custom.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged

def build_climate_index_schools_v2(
    df: pd.DataFrame,
    *,
    bad_geom_col: str = "FLAG_BAD_GEOM",
    bad_geom_value: int = 0,
    cap_q_final: float = 0.99,
    weights: Optional[dict] = None,
    normalize_final: bool = True,
) -> pd.DataFrame:
    """
    Climate index for schools with clean structure:
      - HEAT: WBGT
      - HYDRO: rain wet + rain dry + SPEI + flood river/coast RP25 + FloodScan
      - GEO: PGA + Landslide
      - EVENT: Cyclone + Fire

    Assumes all input columns are already [0,1] normalized at school level.
    Produces:
      CLIM_HEAT, CLIM_HYDRO, CLIM_GEO, CLIM_EVENT, CLIM_RAW, CLIM_IDX
    """
    df = df.copy()

    default_weights = {
        "heat": {"WBGT_IDX_excess": 1.0},
        "hydro": {
            "r3q_H_wet_total_norm": 0.18,
            "r3q_H_dry_total_norm": 0.18,
            "Drought_spei1p5_IDX": 0.18,
            "Drought_spei2_IDX": 0.12,
            "FloodRiverIDX": 0.14,
            "FloodCoastIDX": 0.05,
            "FloodScanIDX_norm": 0.15,
        },
        "geo": {
            "PGA_IDX": 0.60,
            "LS_IDX": 0.40,
        },
        "event": {
            "CycIDX_norm": 0.60,
            "FireIDX_norm": 0.40,
        },
        "modules": {
            "HEAT": 0.25,
            "HYDRO": 0.40,
            "GEO": 0.15,
            "EVENT": 0.20,
        },
    }

    weights = _merge_weights(default_weights, weights)

    valid = df[bad_geom_col].astype(str).str.lower().eq(str(bad_geom_value).lower())

    WBGT = _safe_col(df, "WBGT_IDX_excess", valid, fill=0.0)

    RAIN_WET = _safe_col(df, "r3q_H_wet_total_norm", valid, fill=0.0)
    RAIN_DRY = _safe_col(df, "r3q_H_dry_total_norm", valid, fill=0.0)
    D15 = _safe_col(df, "Drought_spei1p5_IDX", valid, fill=0.0)
    D20 = _safe_col(df, "Drought_spei2_IDX", valid, fill=0.0)
    RIV = _safe_col(df, "FloodRiverIDX", valid, fill=0.0)
    CST = _safe_col(df, "FloodCoastIDX", valid, fill=0.0)
    FSC = _safe_col(df, "FloodScanIDX_norm", valid, fill=0.0)

    PGA = _safe_col(df, "PGA_IDX", valid, fill=0.0)
    LS = _safe_col(df, "LS_IDX", valid, fill=0.0)

    CYC = _safe_col(df, "CycIDX_norm", valid, fill=0.0)
    WFR = _safe_col(df, "FireIDX_norm", valid, fill=0.0)

    df["CLIM_HEAT"] = np.nan
    df.loc[valid, "CLIM_HEAT"] = WBGT.loc[valid].values

    hydro_w = weights["hydro"]
    df["CLIM_HYDRO"] = np.nan
    df.loc[valid, "CLIM_HYDRO"] = (
        hydro_w.get("r3q_H_wet_total_norm", 0.0) * RAIN_WET.loc[valid].values +
        hydro_w.get("r3q_H_dry_total_norm", 0.0) * RAIN_DRY.loc[valid].values +
        hydro_w.get("Drought_spei1p5_IDX", 0.0) * D15.loc[valid].values +
        hydro_w.get("Drought_spei2_IDX", 0.0) * D20.loc[valid].values +
        hydro_w.get("FloodRiverIDX", 0.0) * RIV.loc[valid].values +
        hydro_w.get("FloodCoastIDX", 0.0) * CST.loc[valid].values +
        hydro_w.get("FloodScanIDX_norm", 0.0) * FSC.loc[valid].values
    )

    geo_w = weights["geo"]
    df["CLIM_GEO"] = np.nan
    df.loc[valid, "CLIM_GEO"] = (
        geo_w.get("PGA_IDX", 0.0) * PGA.loc[valid].values +
        geo_w.get("LS_IDX", 0.0) * LS.loc[valid].values
    )

    event_w = weights["event"]
    df["CLIM_EVENT"] = np.nan
    df.loc[valid, "CLIM_EVENT"] = (
        event_w.get("CycIDX_norm", 0.0) * CYC.loc[valid].values +
        event_w.get("FireIDX_norm", 0.0) * WFR.loc[valid].values
    )

    mod_w = weights["modules"]
    df["CLIM_RAW"] = np.nan
    df.loc[valid, "CLIM_RAW"] = (
        mod_w.get("HEAT", 0.0)  * df.loc[valid, "CLIM_HEAT"].values +
        mod_w.get("HYDRO", 0.0) * df.loc[valid, "CLIM_HYDRO"].values +
        mod_w.get("GEO", 0.0)   * df.loc[valid, "CLIM_GEO"].values +
        mod_w.get("EVENT", 0.0) * df.loc[valid, "CLIM_EVENT"].values
    )

    df["CLIM_IDX"] = np.nan
    if normalize_final:
        df.loc[valid, "CLIM_IDX"] = robust_minmax(df.loc[valid, "CLIM_RAW"], cap_q=cap_q_final).values
    else:
        df.loc[valid, "CLIM_IDX"] = df.loc[valid, "CLIM_RAW"].values

    return df


def build_social_index_schools(
    df: pd.DataFrame,
    *,
    bad_geom_col: str = "FLAG_BAD_GEOM",
    bad_geom_value: int = 0,
    cap_q_final: float = 0.99,
    weights: Optional[dict] = None,
    normalize_final: bool = True,
) -> pd.DataFrame:
    """
    SOCIAL vulnerability index at school level.
    """
    df = df.copy()

    default_weights = {
        "components": {
            "PovertyMPI_IDX": 0.40,
            "MalnutritionIDX_norm": 0.60,
        }
    }
    weights = _merge_weights(default_weights, weights)

    valid = df[bad_geom_col].astype(str).str.lower().eq(str(bad_geom_value).lower())

    MPI = _safe_col(df, "PovertyMPI_IDX", valid, fill=0.0)
    MAL = _safe_col(df, "MalnutritionIDX_norm", valid, fill=0.0)

    w = weights["components"]

    df["SOC_POV"] = np.nan
    df.loc[valid, "SOC_POV"] = MPI.loc[valid].values

    df["SOC_MAL"] = np.nan
    df.loc[valid, "SOC_MAL"] = MAL.loc[valid].values

    df["SOCIAL_RAW"] = np.nan
    df.loc[valid, "SOCIAL_RAW"] = (
        w.get("PovertyMPI_IDX", 0.0) * df.loc[valid, "SOC_POV"].values +
        w.get("MalnutritionIDX_norm", 0.0) * df.loc[valid, "SOC_MAL"].values
    )

    df["SOCIAL_IDX"] = np.nan
    if normalize_final:
        df.loc[valid, "SOCIAL_IDX"] = robust_minmax(df.loc[valid, "SOCIAL_RAW"], cap_q=cap_q_final).values
    else:
        df.loc[valid, "SOCIAL_IDX"] = df.loc[valid, "SOCIAL_RAW"].values

    return df


def build_access_index_schools(
    df: pd.DataFrame,
    *,
    bad_geom_col: str = "FLAG_BAD_GEOM",
    bad_geom_value: int = 0,
    cap_q_final: float = 0.99,
    weights: Optional[dict] = None,
    normalize_final: bool = True,
) -> pd.DataFrame:
    """
    ACCESS/Infrastructure index at school level.
    """
    df = df.copy()

    default_weights = {
        "components": {
            "Health_Dist_IDX": 0.35,
            "HV_Dist_IDX": 0.25,
            "RoadIsolationIDX": 0.40,
        }
    }
    weights = _merge_weights(default_weights, weights)

    valid = df[bad_geom_col].astype(str).str.lower().eq(str(bad_geom_value).lower())

    H = _safe_col(df, "Health_Dist_IDX", valid, fill=0.0)
    V = _safe_col(df, "HV_Dist_IDX", valid, fill=0.0)
    R = _safe_col(df, "RoadIsolationIDX", valid, fill=0.0)

    w = weights["components"]

    df["ACC_HEALTH"] = np.nan
    df.loc[valid, "ACC_HEALTH"] = H.loc[valid].values

    df["ACC_HV"] = np.nan
    df.loc[valid, "ACC_HV"] = V.loc[valid].values

    df["ACC_ROADS"] = np.nan
    df.loc[valid, "ACC_ROADS"] = R.loc[valid].values

    df["ACCESS_RAW"] = np.nan
    df.loc[valid, "ACCESS_RAW"] = (
        w.get("Health_Dist_IDX", 0.0) * df.loc[valid, "ACC_HEALTH"].values +
        w.get("HV_Dist_IDX", 0.0)     * df.loc[valid, "ACC_HV"].values +
        w.get("RoadIsolationIDX", 0.0) * df.loc[valid, "ACC_ROADS"].values
    )

    df["ACCESS_IDX"] = np.nan
    if normalize_final:
        df.loc[valid, "ACCESS_IDX"] = robust_minmax(df.loc[valid, "ACCESS_RAW"], cap_q=cap_q_final).values
    else:
        df.loc[valid, "ACCESS_IDX"] = df.loc[valid, "ACCESS_RAW"].values

    return df