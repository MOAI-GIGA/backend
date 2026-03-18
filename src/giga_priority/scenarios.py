from itertools import product
from typing import Dict, Any, List
import pandas as pd

from .scaling import robust_minmax


def scores_to_weights(score_dict: Dict[str, int]) -> Dict[str, float]:
    vals = {k: float(v) for k, v in score_dict.items()}
    total = sum(vals.values())
    if total <= 0:
        raise ValueError("Sum of scores must be > 0")
    return {k: v / total for k, v in vals.items()}


def make_scenario_name(
    scenario: Dict[str, Any],
    prefix: str = "schools_priority_index"
) -> str:
    top = scenario["top_scores"]
    dom = scenario["dominant_group"]

    top_part = f"cli{top['climate']}_soc{top['social']}_acc{top['access']}"

    if dom == "climate":
        s = scenario["climate_scores"]
        sub_part = f"hea{s['heat']}_geo{s['geo']}_sho{s['event']}_hyd{s['hydro']}"
    elif dom == "social":
        s = scenario["social_scores"]
        sub_part = f"pov{s['poverty']}_nut{s['malnutrition']}"
    elif dom == "access":
        s = scenario["access_scores"]
        sub_part = f"hea{s['health']}_pow{s['power']}_roa{s['roads']}"
    elif dom == "balanced":
        sub_part = "fullbalanced"
    else:
        raise ValueError(f"Unknown dominant_group: {dom}")

    return f"{prefix}-{top_part}-{sub_part}"


def scenario_to_weight_payload(scenario: Dict[str, Any]) -> Dict[str, Any]:
    top_w = scores_to_weights(scenario["top_scores"])
    clim_w = scores_to_weights(scenario["climate_scores"])
    soc_w = scores_to_weights(scenario["social_scores"])
    acc_w = scores_to_weights(scenario["access_scores"])

    return {
        "top_weights": {
            "clim": top_w["climate"],
            "social": top_w["social"],
            "access": top_w["access"],
        },
        "climate_weights": {
            "modules": {
                "HEAT": clim_w["heat"],
                "HYDRO": clim_w["hydro"],
                "GEO": clim_w["geo"],
                "EVENT": clim_w["event"],
            },
            "event": {
                "CycIDX_norm": 0.60,
                "FireIDX_norm": 0.40,
            },
        },
        "social_weights": {
            "components": {
                "PovertyMPI_IDX": soc_w["poverty"],
                "MalnutritionIDX_norm": soc_w["malnutrition"],
            }
        },
        "access_weights": {
            "components": {
                "Health_Dist_IDX": acc_w["health"],
                "HV_Dist_IDX": acc_w["power"],
                "RoadIsolationIDX": acc_w["roads"],
            }
        },
    }


def build_priority_score_from_weights(
    df: pd.DataFrame,
    *,
    clim_col: str = "CLIM_IDX",
    social_col: str = "SOCIAL_IDX",
    access_col: str = "ACCESS_IDX",
    top_weights: Dict[str, float],
    cap_q_final: float = 0.99,
) -> pd.Series:
    raw = (
        float(top_weights["clim"])   * df[clim_col].astype(float).fillna(0.0) +
        float(top_weights["social"]) * df[social_col].astype(float).fillna(0.0) +
        float(top_weights["access"]) * df[access_col].astype(float).fillna(0.0)
    )
    return robust_minmax(raw, cap_q=cap_q_final)


def _group_keys(group: str) -> List[str]:
    if group == "climate":
        return ["heat", "hydro", "geo", "event"]
    elif group == "social":
        return ["poverty", "malnutrition"]
    elif group == "access":
        return ["health", "power", "roads"]
    else:
        raise ValueError("group must be climate|social|access")


def generate_subgroup_scenarios(
    group: str,
    *,
    include_all_medium: bool = True,
    allow_all_low_others: bool = False,
) -> List[Dict[str, int]]:
    keys = _group_keys(group)
    out: List[Dict[str, int]] = []

    if include_all_medium:
        out.append({k: 2 for k in keys})

    for high_key in keys:
        other_keys = [k for k in keys if k != high_key]

        for vals in product([1, 2], repeat=len(other_keys)):
            if (not allow_all_low_others) and all(v == 1 for v in vals):
                continue

            cfg = {k: 2 for k in keys}
            cfg[high_key] = 3
            for k, v in zip(other_keys, vals):
                cfg[k] = int(v)
            out.append(cfg)

    unique = []
    seen = set()
    for d in out:
        key = tuple((k, d[k]) for k in sorted(d))
        if key not in seen:
            seen.add(key)
            unique.append(d)

    return unique


def generate_priority_scenarios(
    *,
    include_all_medium_internal: bool = True,
    allow_all_low_others: bool = False,
    include_full_full_balanced: bool = True,
) -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []

    top_templates = {
        "climate": [
            {"climate": 3, "social": 2, "access": 2},
            {"climate": 3, "social": 2, "access": 1},
            {"climate": 3, "social": 1, "access": 2},
        ],
        "social": [
            {"climate": 2, "social": 3, "access": 2},
            {"climate": 1, "social": 3, "access": 2},
            {"climate": 2, "social": 3, "access": 1},
        ],
        "access": [
            {"climate": 2, "social": 2, "access": 3},
            {"climate": 1, "social": 2, "access": 3},
            {"climate": 2, "social": 1, "access": 3},
        ],
    }

    if allow_all_low_others:
        top_templates["climate"].append({"climate": 3, "social": 1, "access": 1})
        top_templates["social"].append({"climate": 1, "social": 3, "access": 1})
        top_templates["access"].append({"climate": 1, "social": 1, "access": 3})

    for dominant_group, top_list in top_templates.items():
        subgroup_cfgs = generate_subgroup_scenarios(
            dominant_group,
            include_all_medium=bool(include_all_medium_internal),
            allow_all_low_others=bool(allow_all_low_others),
        )

        for top_scores in top_list:
            for sub_cfg in subgroup_cfgs:
                scenario = {
                    "dominant_group": dominant_group,
                    "top_scores": dict(top_scores),
                    "climate_scores": {"heat": 2, "hydro": 2, "geo": 2, "event": 2},
                    "social_scores": {"poverty": 2, "malnutrition": 2},
                    "access_scores": {"health": 2, "power": 2, "roads": 2},
                }

                if dominant_group == "climate":
                    scenario["climate_scores"] = dict(sub_cfg)
                elif dominant_group == "social":
                    scenario["social_scores"] = dict(sub_cfg)
                elif dominant_group == "access":
                    scenario["access_scores"] = dict(sub_cfg)

                scenario["scenario_name"] = make_scenario_name(scenario)
                scenarios.append(scenario)

    if include_full_full_balanced:
        scenario = {
            "dominant_group": "balanced",
            "top_scores": {"climate": 2, "social": 2, "access": 2},
            "climate_scores": {"heat": 2, "hydro": 2, "geo": 2, "event": 2},
            "social_scores": {"poverty": 2, "malnutrition": 2},
            "access_scores": {"health": 2, "power": 2, "roads": 2},
        }
        scenario["scenario_name"] = make_scenario_name(scenario)
        scenarios.append(scenario)

    unique = []
    seen = set()
    for sc in scenarios:
        nm = sc["scenario_name"]
        if nm not in seen:
            seen.add(nm)
            unique.append(sc)

    return unique