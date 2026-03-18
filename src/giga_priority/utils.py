from pathlib import Path


def ensure_dir(path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_slug(s: str) -> str:
    s = str(s).strip()
    for ch in [" ", "/", "\\", ":", ";", ",", "|", "\t", "\n"]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s or "NA"


def scenario_name_for_export(scenario_name: str) -> str:
    """
    Change 'hea' -> 'ext' only in export file names.
    """
    return safe_slug(str(scenario_name)).replace("hea", "ext")