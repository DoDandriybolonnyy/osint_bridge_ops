from datetime import datetime
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


class SensorType(str, Enum):
    EO_DIGITAL = "eo_digital"
    FPV_ANALOG = "fpv_analog"
    LWIR_THERMAL = "lwir_thermal"
    SATELLITE_EO = "satellite_eo"


class CameraAngle(str, Enum):
    NADIR_90 = "nadir_90"
    OBLIQUE_30_60 = "oblique_30_60"
    LOW_FPV = "low_fpv"


class Biome(str, Enum):
    FOREST_BELT = "forest_belt"
    ARABLE_FIELD = "arable_field"
    URBAN_RUINS = "urban_ruins"
    INDUSTRIAL = "industrial"
    ROAD_NETWORK = "road_network"


class Season(str, Enum):
    WINTER_SNOW = "winter_snow"
    MUD_OFFSEASON = "mud_offseason"
    GREEN_SUMMER = "green_summer"


class BackgroundClass(str, Enum):
    CLEAN_TERRAIN = "clean_terrain"
    HARD_NEGATIVE = "hard_negative"


class CoverageCell(BaseModel):
    cell_id: str = Field(..., min_length=3)
    priority: Literal["P0", "P1", "P2"]
    sensor_type: SensorType
    camera_angle: CameraAngle
    biome: Biome
    season: Season
    background_class: BackgroundClass
    target_frames: int = Field(..., gt=0)
    max_frames_per_video: int = Field(..., gt=0)


class CoverageMatrixConfig(BaseModel):
    dataset_version: str
    background_ratio_target: float = Field(..., ge=0.05, le=0.20)
    cells: list[CoverageCell]

    @field_validator("cells")
    @classmethod
    def check_unique_cell_ids(cls, v: list[CoverageCell]) -> list[CoverageCell]:
        ids = [c.cell_id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate cell_id found in coverage_matrix.yaml")
        return v


class SourceConfig(BaseModel):
    source_id: str
    platform: Literal["telegram", "youtube", "stac"]
    handle_or_query: str  # @channel, ytsearch або URL STAC API
    enabled: bool = True
    trust_tier: Literal["A", "B", "C"] = "B"
    expected_sensors: list[SensorType]
    expected_biomes: list[Biome]
    expected_seasons: list[Season]
    include_keywords: list[str] = Field(default_factory=list)
    exclude_keywords: list[str] = Field(default_factory=list)
    min_duration_sec: int = 10
    max_duration_sec: int = 600
    min_height_px: int = 480
    max_file_size_mb: int = 250
    date_from: Optional[str] = None
    # STAC-специфічні поля
    stac_collection: Optional[str] = None
    bbox: Optional[list[float]] = None       # [min_lon, min_lat, max_lon, max_lat]
    max_cloud_cover: float = 15.0
    asset_key: str = "visual"                # True Color RGB у Sentinel-2 L2A
    date_from: Optional[str] = None
    date_to: Optional[str] = None


class SourcesRegistryConfig(BaseModel):
    sources: list[SourceConfig]


class RawAssetRecord(BaseModel):
    asset_id: str                    # sha256(platform:source_id:external_post_id)
    source_id: str
    platform: Literal["telegram", "youtube", "stac"]
    external_post_id: str
    published_at: Optional[datetime] = None
    file_path: str
    sha256_file: str
    duration_sec: float
    width: int
    height: int
    target_cell_ids: list[str]       # Які прогалини матриці потенційно закриває
    source_tier: str = "osint_bridge"
    caption_excerpt: str = ""
    status: Literal[
        "ingested",
        "duplicate_binary",
        "rejected_prefilter",
        "ready_for_extraction",
        "extracted",
        "rejected_quality",
        "rejected_audit",
    ] = "ingested"
    
class SensorQualityGate(BaseModel):
    min_laplacian_var: float = Field(..., ge=0.0)
    min_brightness: float = Field(..., ge=0.0, le=255.0)
    max_brightness: float = Field(..., ge=0.0, le=255.0)
    min_contrast_std: float = Field(..., ge=0.0)
    max_ssim_similarity: float = Field(..., gt=0.0, le=1.0)
    border_crop_pct: float = Field(default=0.0, ge=0.0, le=0.25)


class ExtractionConfig(BaseModel):
    intro_trim_pct: float = Field(default=0.05, ge=0.0, le=0.25)
    outro_trim_pct: float = Field(default=0.05, ge=0.0, le=0.25)
    min_resolution_px: int = Field(default=320, ge=64)
    probes_per_bucket: int = Field(default=4, ge=1, le=20)
    tile_size_px: int = Field(default=640, ge=256)
    tile_max_black_ratio: float = Field(default=0.15, ge=0.0, le=0.5)
    osd_static_ratio_threshold: float = Field(default=0.008, ge=0.0, le=1.0)
    jpeg_quality: int = Field(default=92, ge=70, le=100)
    sensor_gates: dict[SensorType, SensorQualityGate]


class ExtractedFrameRecord(BaseModel):
    frame_id: str                    # sha256(asset_id:seq_idx)[:24]
    asset_id: str
    source_id: str
    sensor_type: SensorType
    timestamp_sec: float
    file_path: str
    sha256_frame: str
    width: int
    height: int
    laplacian_var: float
    brightness_mean: float
    ssim_prev: float
    osd_risk_flag: bool = False
    osd_static_ratio: float = 0.0
    crop_applied: bool = False
    target_cell_ids: list[str]
    status: Literal[
        "extracted", "dedup_passed", "dedup_rejected", "vlm_clean", "vlm_rejected"
    ] = "extracted"
    
class DedupConfig(BaseModel):
    phash_max_hamming: int = Field(default=8, ge=0, le=32)
    embedding_enabled: bool = True
    embedding_model: str = "ViT-B-32"
    embedding_pretrained: str = "laion2b_s34b_b79k"
    embedding_batch_size: int = Field(default=16, ge=1, le=128)
    embedding_max_cosine_sim: float = Field(default=0.92, gt=0.5, le=1.0)
    same_sensor_only: bool = True    
    
class DetectorGateConfig(BaseModel):
    enabled: bool = True
    model_name: str = "yolo11n.pt"
    conf_threshold: float = Field(default=0.35, gt=0.0, lt=1.0)
    imgsz: int = Field(default=640, ge=320, le=1280)
    max_box_area_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    skip_sensors: list[SensorType] = Field(default_factory=lambda: [SensorType.SATELLITE_EO])
    forbidden_classes_clean: list[str] = Field(default_factory=list)
    forbidden_classes_hardneg: list[str] = Field(default_factory=list)


class ScreeningConfig(BaseModel):
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    softmax_temperature: float = Field(default=0.03, gt=0.001, le=1.0)
    min_aerial_score: float = Field(default=0.55, gt=0.0, lt=1.0)
    positive_prompts: list[str] = Field(..., min_length=1)
    negative_prompts: dict[str, str]
    biome_prompts: dict[Biome, str]
    season_prompts: dict[Season, str]
    detector: DetectorGateConfig = Field(default_factory=DetectorGateConfig)
    
class ExportConfig(BaseModel):
    copy_mode: Literal["copy", "hardlink"] = "copy"
    create_empty_obb_labels: bool = True
    tier1_min_aerial_score: float = Field(default=0.80, gt=0.0, le=1.0)
    clean_qa_sample_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    split_ratios: dict[Literal["train", "val", "test"], float] = Field(
        default_factory=lambda: {"train": 0.80, "val": 0.10, "test": 0.10}
    )
    label_studio_image_prefix: str = "/data/local-files/?d="
    label_studio_max_batch_size: int = Field(default=200, ge=1, le=5000)

    @model_validator(mode="after")
    def _validate_splits(self) -> "ExportConfig":
        total = sum(self.split_ratios.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"split_ratios must sum to 1.0, got {total:.4f}")
        return self


class HandoffManifestRecord(BaseModel):
    release_id: str
    frame_id: str
    asset_id: str
    source_id: str
    platform: str
    source_tier: str
    split_group_id: str
    recommended_split: Literal["train", "val", "test"]
    cluster_id: str
    rel_image_path: str
    rel_label_path: Optional[str] = None
    sha256_frame: str
    width: int
    height: int
    sensor_type: SensorType
    background_class: BackgroundClass
    assigned_cell_id: Optional[str] = None
    predicted_biome: Optional[str] = None
    predicted_season: Optional[str] = None
    quality_tier: Literal["tier_1", "tier_2"]
    route: Literal["direct_release_negative", "label_studio_batch"]
    qa_audit_sample: bool = False
    aerial_score: float
    laplacian_var: float
    osd_risk_flag: bool
    osd_static_ratio: float
    detected_objects: list[dict] = Field(default_factory=list)