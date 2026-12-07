from dataclasses import dataclass
from pathlib import Path
import yaml
from src.schemas import CoverageCell, CoverageMatrixConfig, SourceConfig, SourcesRegistryConfig
from src.state_db import StateDB


@dataclass
class HarvestPlan:
    source: SourceConfig
    matched_cells: list[CoverageCell]
    estimated_videos_needed: int


PRIORITY_WEIGHT = {"P0": 0, "P1": 1, "P2": 2}


def load_configs(matrix_path: Path, sources_path: Path) -> tuple[CoverageMatrixConfig, SourcesRegistryConfig]:
    with open(matrix_path, "r", encoding="utf-8") as f:
        matrix_cfg = CoverageMatrixConfig(**yaml.safe_load(f))
    with open(sources_path, "r", encoding="utf-8") as f:
        sources_cfg = SourcesRegistryConfig(**yaml.safe_load(f))
    return matrix_cfg, sources_cfg


def build_harvest_plans(
    matrix_cfg: CoverageMatrixConfig,
    sources_cfg: SourcesRegistryConfig,
    db: StateDB,
) -> tuple[list[dict], list[HarvestPlan]]:
    collected = db.get_collected_frames_map()
    deficit_cells: list[tuple[CoverageCell, int]] = []
    gap_report: list[dict] = []

    for cell in sorted(matrix_cfg.cells, key=lambda c: PRIORITY_WEIGHT[c.priority]):
        done = collected.get(cell.cell_id, 0)
        deficit = max(0, cell.target_frames - done)
        gap_report.append({
            "cell_id": cell.cell_id,
            "priority": cell.priority,
            "target": cell.target_frames,
            "collected": done,
            "deficit": deficit,
        })
        if deficit > 0:
            deficit_cells.append((cell, deficit))

    plans: list[HarvestPlan] = []
    for src in sources_cfg.sources:
        if not src.enabled:
            continue
        matched: list[CoverageCell] = []
        videos_needed = 0
        for cell, deficit in deficit_cells:
            if (
                cell.sensor_type in src.expected_sensors
                and cell.biome in src.expected_biomes
                and cell.season in src.expected_seasons
            ):
                matched.append(cell)
                videos_needed += (deficit + cell.max_frames_per_video - 1) // cell.max_frames_per_video

        if matched:
            plans.append(HarvestPlan(
                source=src,
                matched_cells=matched,
                estimated_videos_needed=videos_needed,
            ))

    return gap_report, plans