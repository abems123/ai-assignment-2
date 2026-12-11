"""Read scenario files without making planning or simulation assumptions."""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Scenario:
    city_graph: dict
    responders: list[dict[str, str | set[str]]]
    incidents: list[dict[str, str | set[str]]]
    road_reports: list[dict[str, str]]
    road_probabilities: dict
    traffic_observations: list[dict[str, str]]
    traffic_probabilities: dict
    shifts: list[dict[str, str]] = field(default_factory=list)
    _shift_file_present: bool = field(default=False, repr=False)

    @property
    def shift_roster(self) -> list[dict[str, str]] | None:
        """Return the supplied roster, even when it contains zero intervals."""
        if self._shift_file_present or self.shifts:
            return self.shifts
        return None


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def read_csv(path: Path) -> list[dict[str, str]]:
    # DictReader handles the blank lines in the supplied CSV files.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def scenarios_for_split(scenarios_dir: Path, split: str) -> list[Path]:
    """Read scenario folders for one split in manifest order."""
    manifest = scenarios_dir / "splits.csv"
    scenarios = []
    listed_folders = set()
    for row in read_csv(manifest):
        folder = scenarios_dir / row["scenario"]
        identity = folder.resolve()
        if identity in listed_folders:
            raise ValueError(f"{manifest} lists {folder} more than once.")
        listed_folders.add(identity)
        if row["split"] == split:
            scenarios.append(folder)
    if not scenarios:
        raise ValueError(f"No {split} days are listed in {manifest}.")
    return scenarios


def parse_skills(value: str | set[str]) -> set[str]:
    """Parse a semicolon-separated field or copy an existing skill set."""
    if isinstance(value, set):
        return value.copy()
    skills = (skill.strip() for skill in value.split(";"))
    return {skill for skill in skills if skill}


def _read_skill_rows(path: Path, column: str) -> list[dict[str, str | set[str]]]:
    return [{**row, column: parse_skills(row[column])} for row in read_csv(path)]


def load_scenario(directory: Path) -> Scenario:
    """Load scenario inputs, including the shift roster when supplied."""
    shifts_path = directory / "shifts.csv"
    shift_file_present = shifts_path.exists()
    return Scenario(
        city_graph=read_json(directory / "city_graph.json"),
        responders=_read_skill_rows(directory / "responders.csv", "capabilities"),
        incidents=_read_skill_rows(directory / "incidents.csv", "required_capability"),
        road_reports=read_csv(directory / "road_reports.csv"),
        road_probabilities=read_json(directory / "road_probabilities.json"),
        traffic_observations=read_csv(directory / "observed_traffic.csv"),
        traffic_probabilities=read_json(directory / "traffic_probabilities.json"),
        shifts=read_csv(shifts_path) if shift_file_present else [],
        _shift_file_present=shift_file_present,
    )
