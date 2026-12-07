import json
import sqlite3
from pathlib import Path
from typing import Optional
from src.schemas import RawAssetRecord, ExtractedFrameRecord


class StateDB:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS raw_assets (
                    asset_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    external_post_id TEXT NOT NULL,
                    published_at TEXT,
                    downloaded_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    file_path TEXT NOT NULL,
                    sha256_file TEXT NOT NULL,
                    duration_sec REAL,
                    width INTEGER,
                    height INTEGER,
                    target_cell_ids TEXT NOT NULL,
                    source_tier TEXT NOT NULL DEFAULT 'osint_bridge',
                    caption_excerpt TEXT,
                    status TEXT NOT NULL,
                    UNIQUE(platform, source_id, external_post_id)
                );

                CREATE INDEX IF NOT EXISTS idx_raw_sha256 ON raw_assets(sha256_file);

                CREATE TABLE IF NOT EXISTS source_checkpoints (
                    source_id TEXT PRIMARY KEY,
                    last_post_id TEXT,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS cell_progress (
                    cell_id TEXT PRIMARY KEY,
                    collected_frames INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS extracted_frames (
                    frame_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    sensor_type TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    extracted_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    file_path TEXT NOT NULL,
                    sha256_frame TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    laplacian_var REAL NOT NULL,
                    brightness_mean REAL NOT NULL,
                    ssim_prev REAL NOT NULL,
                    osd_risk_flag INTEGER NOT NULL DEFAULT 0,
                    osd_static_ratio REAL NOT NULL DEFAULT 0.0,
                    crop_applied INTEGER NOT NULL DEFAULT 0,
                    target_cell_ids TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'extracted',
                    FOREIGN KEY(asset_id) REFERENCES raw_assets(asset_id)
                );

                CREATE INDEX IF NOT EXISTS idx_frames_asset ON extracted_frames(asset_id);
                CREATE INDEX IF NOT EXISTS idx_frames_sha256 ON extracted_frames(sha256_frame);

                CREATE TABLE IF NOT EXISTS frame_dedup_index (
                    frame_id TEXT PRIMARY KEY,
                    sensor_type TEXT NOT NULL,
                    phash_hex TEXT NOT NULL,
                    cluster_id TEXT NOT NULL,
                    dup_stage TEXT NOT NULL,
                    duplicate_of TEXT,
                    similarity_score REAL NOT NULL DEFAULT 0.0,
                    embedding_blob BLOB,
                    processed_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(frame_id) REFERENCES extracted_frames(frame_id)
                );

                CREATE INDEX IF NOT EXISTS idx_dedup_sensor ON frame_dedup_index(sensor_type, dup_stage);
                CREATE INDEX IF NOT EXISTS idx_dedup_cluster ON frame_dedup_index(cluster_id);
                
                CREATE TABLE IF NOT EXISTS frame_screening (
                    frame_id TEXT PRIMARY KEY,
                    aerial_score REAL NOT NULL,
                    reject_reason TEXT,
                    predicted_biome TEXT,
                    biome_conf REAL NOT NULL DEFAULT 0.0,
                    predicted_season TEXT,
                    season_conf REAL NOT NULL DEFAULT 0.0,
                    detected_objects_json TEXT NOT NULL DEFAULT '[]',
                    max_det_area_ratio REAL NOT NULL DEFAULT 0.0,
                    assigned_cell_id TEXT,
                    screened_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(frame_id) REFERENCES extracted_frames(frame_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_screening_cell ON frame_screening(assigned_cell_id);
                
                CREATE TABLE IF NOT EXISTS export_batches (
                    release_id TEXT PRIMARY KEY,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    export_dir TEXT NOT NULL,
                    total_frames INTEGER NOT NULL,
                    tier1_count INTEGER NOT NULL,
                    tier2_count INTEGER NOT NULL,
                    ls_tasks_count INTEGER NOT NULL,
                    manifest_sha256 TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS export_items (
                    release_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    quality_tier TEXT NOT NULL,
                    route TEXT NOT NULL,
                    recommended_split TEXT NOT NULL,
                    PRIMARY KEY(release_id, frame_id),
                    FOREIGN KEY(release_id) REFERENCES export_batches(release_id) ON DELETE CASCADE,
                    FOREIGN KEY(frame_id) REFERENCES extracted_frames(frame_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_export_items_frame ON export_items(frame_id);
            """)

    def post_exists(self, platform: str, source_id: str, external_post_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM raw_assets WHERE platform=? AND source_id=? AND external_post_id=?",
                (platform, source_id, str(external_post_id)),
            ).fetchone()
            return row is not None

    def binary_hash_exists(self, sha256_file: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT asset_id FROM raw_assets WHERE sha256_file=? LIMIT 1",
                (sha256_file,),
            ).fetchone()
            return row["asset_id"] if row else None

    def register_asset(self, record: RawAssetRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO raw_assets (
                    asset_id, source_id, platform, external_post_id, published_at,
                    file_path, sha256_file, duration_sec, width, height,
                    target_cell_ids, source_tier, caption_excerpt, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.asset_id,
                    record.source_id,
                    record.platform,
                    str(record.external_post_id),
                    record.published_at.isoformat() if record.published_at else None,
                    record.file_path,
                    record.sha256_file,
                    record.duration_sec,
                    record.width,
                    record.height,
                    json.dumps(record.target_cell_ids),
                    record.source_tier,
                    record.caption_excerpt[:300],
                    record.status,
                ),
            )

    def get_checkpoint(self, source_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_post_id FROM source_checkpoints WHERE source_id=?",
                (source_id,),
            ).fetchone()
            return row["last_post_id"] if row else None

    def update_checkpoint(self, source_id: str, last_post_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO source_checkpoints (source_id, last_post_id, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(source_id) DO UPDATE SET
                    last_post_id = excluded.last_post_id,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (source_id, str(last_post_id)),
            )

    def get_collected_frames_map(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT cell_id, collected_frames FROM cell_progress").fetchall()
            return {r["cell_id"]: r["collected_frames"] for r in rows}
    
    def external_post_exists(self, platform: str, external_post_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM raw_assets WHERE platform=? AND external_post_id=? LIMIT 1",
                (platform, str(external_post_id)),
            ).fetchone()
            return row is not None   
        
    def get_assets_for_extraction(
        self, source_id: Optional[str] = None, limit: int = 50
    ) -> list[dict]:
        query = "SELECT * FROM raw_assets WHERE status = 'ingested'"
        params: list = []
        if source_id:
            query += " AND source_id = ?"
            params.append(source_id)
        query += " ORDER BY downloaded_at ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["target_cell_ids"] = json.loads(item["target_cell_ids"])
                result.append(item)
            return result

    def frame_hash_exists(self, sha256_frame: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM extracted_frames WHERE sha256_frame=? LIMIT 1",
                (sha256_frame,),
            ).fetchone()
            return row is not None

    def register_extracted_frame(self, record: ExtractedFrameRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO extracted_frames (
                    frame_id, asset_id, source_id, sensor_type, timestamp_sec,
                    file_path, sha256_frame, width, height, laplacian_var,
                    brightness_mean, ssim_prev, osd_risk_flag, osd_static_ratio,
                    crop_applied, target_cell_ids, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.frame_id,
                    record.asset_id,
                    record.source_id,
                    record.sensor_type.value,
                    record.timestamp_sec,
                    record.file_path,
                    record.sha256_frame,
                    record.width,
                    record.height,
                    record.laplacian_var,
                    record.brightness_mean,
                    record.ssim_prev,
                    int(record.osd_risk_flag),
                    record.osd_static_ratio,
                    int(record.crop_applied),
                    json.dumps(record.target_cell_ids),
                    record.status,
                ),
            )

    def update_asset_status(self, asset_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE raw_assets SET status=? WHERE asset_id=?",
                (status, asset_id),
            ) 
            
    def get_frames_for_dedup(self, source_id: Optional[str] = None) -> list[dict]:
        """Повертає кадри у статусі 'extracted', відсортовані від найкращої якості до гіршої."""
        query = """
            SELECT frame_id, asset_id, source_id, sensor_type, file_path,
                   laplacian_var, osd_risk_flag
            FROM extracted_frames
            WHERE status = 'extracted'
        """
        params: list = []
        if source_id:
            query += " AND source_id = ?"
            params.append(source_id)
        query += " ORDER BY osd_risk_flag ASC, laplacian_var DESC, frame_id ASC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def get_dedup_reference_index(self, sensor_type: Optional[str] = None) -> list[dict]:
        """Завантажує вже прийняті унікальні кадри для інкрементального порівняння."""
        query = """
            SELECT d.frame_id, d.sensor_type, d.phash_hex, d.cluster_id, d.embedding_blob
            FROM frame_dedup_index d
            JOIN extracted_frames f ON f.frame_id = d.frame_id
            WHERE d.dup_stage = 'unique'
              AND f.status IN ('dedup_passed', 'vlm_clean')
        """
        params: list = []
        if sensor_type:
            query += " AND d.sensor_type = ?"
            params.append(sensor_type)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def save_dedup_decision(
        self,
        frame_id: str,
        sensor_type: str,
        phash_hex: str,
        cluster_id: str,
        dup_stage: str,
        duplicate_of: Optional[str],
        similarity_score: float,
        embedding_blob: Optional[bytes],
    ) -> None:
        new_status = "dedup_passed" if dup_stage == "unique" else "dedup_rejected"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frame_dedup_index (
                    frame_id, sensor_type, phash_hex, cluster_id, dup_stage,
                    duplicate_of, similarity_score, embedding_blob, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    frame_id,
                    sensor_type,
                    phash_hex,
                    cluster_id,
                    dup_stage,
                    duplicate_of,
                    float(similarity_score),
                    embedding_blob,
                ),
            )
            conn.execute(
                "UPDATE extracted_frames SET status = ? WHERE frame_id = ?",
                (new_status, frame_id),
            )
            
    def get_frames_for_screening(self, source_id: Optional[str] = None) -> list[dict]:
        """Повертає унікальні кадри (dedup_passed) разом із збереженими CLIP-ембедингами."""
        query = """
            SELECT f.frame_id, f.asset_id, f.source_id, f.sensor_type,
                   f.file_path, f.target_cell_ids, d.embedding_blob
            FROM extracted_frames f
            LEFT JOIN frame_dedup_index d ON d.frame_id = f.frame_id
            WHERE f.status = 'dedup_passed'
        """
        params: list = []
        if source_id:
            query += " AND f.source_id = ?"
            params.append(source_id)
        query += " ORDER BY f.source_id, f.asset_id, f.frame_id"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["target_cell_ids"] = json.loads(item["target_cell_ids"])
                out.append(item)
            return out

    def save_screening_decision(
        self,
        frame_id: str,
        passed: bool,
        aerial_score: float,
        reject_reason: Optional[str],
        predicted_biome: Optional[str],
        biome_conf: float,
        predicted_season: Optional[str],
        season_conf: float,
        detected_objects: list[dict],
        max_det_area_ratio: float,
        assigned_cell_id: Optional[str],
    ) -> None:
        new_status = "vlm_clean" if passed else "vlm_rejected"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frame_screening (
                    frame_id, aerial_score, reject_reason, predicted_biome, biome_conf,
                    predicted_season, season_conf, detected_objects_json,
                    max_det_area_ratio, assigned_cell_id, screened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    frame_id,
                    float(aerial_score),
                    reject_reason,
                    predicted_biome,
                    float(biome_conf),
                    predicted_season,
                    float(season_conf),
                    json.dumps(detected_objects),
                    float(max_det_area_ratio),
                    assigned_cell_id if passed else None,
                ),
            )
            conn.execute(
                "UPDATE extracted_frames SET status = ? WHERE frame_id = ?",
                (new_status, frame_id),
            )

    def recompute_cell_progress(self) -> dict[str, int]:
        """Синхронізує таблицю cell_progress із фактичною кількістю vlm_clean кадрів."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.assigned_cell_id AS cell_id, COUNT(*) AS cnt
                FROM frame_screening s
                JOIN extracted_frames f ON f.frame_id = s.frame_id
                WHERE f.status = 'vlm_clean' AND s.assigned_cell_id IS NOT NULL
                GROUP BY s.assigned_cell_id
                """
            ).fetchall()
            conn.execute("DELETE FROM cell_progress")
            progress = {}
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO cell_progress (cell_id, collected_frames, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    """,
                    (r["cell_id"], r["cnt"]),
                )
                progress[r["cell_id"]] = int(r["cnt"])
            return progress
        
    def export_release_exists(self, release_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM export_batches WHERE release_id=? LIMIT 1",
                (release_id,),
            ).fetchone()
            return row is not None

    def get_frames_for_export(
        self, only_new: bool = False, source_id: Optional[str] = None
    ) -> list[dict]:
        """Повертає всі vlm_clean кадри з повним lineage для експорту в data_ops_lab."""
        query = """
            SELECT
                f.frame_id, f.asset_id, f.source_id, f.sensor_type, f.file_path,
                f.sha256_frame, f.width, f.height, f.laplacian_var,
                f.osd_risk_flag, f.osd_static_ratio,
                r.platform, r.source_tier,
                COALESCE(d.cluster_id, f.frame_id) AS cluster_id,
                s.aerial_score, s.predicted_biome, s.predicted_season,
                s.detected_objects_json, s.assigned_cell_id
            FROM extracted_frames f
            JOIN raw_assets r ON r.asset_id = f.asset_id
            JOIN frame_screening s ON s.frame_id = f.frame_id
            LEFT JOIN frame_dedup_index d ON d.frame_id = f.frame_id
            WHERE f.status = 'vlm_clean'
        """
        params: list = []
        if only_new:
            query += " AND NOT EXISTS (SELECT 1 FROM export_items ei WHERE ei.frame_id = f.frame_id)"
        if source_id:
            query += " AND f.source_id = ?"
            params.append(source_id)
        query += " ORDER BY f.source_id, f.asset_id, f.frame_id"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["detected_objects"] = json.loads(item.pop("detected_objects_json") or "[]")
                out.append(item)
            return out

    def register_export_batch(
        self,
        release_id: str,
        export_dir: str,
        total_frames: int,
        tier1_count: int,
        tier2_count: int,
        ls_tasks_count: int,
        manifest_sha256: str,
        items: list[tuple[str, str, str, str]],
    ) -> None:
        """Фіксує ім'ютабельний реліз експорту. items: [(frame_id, tier, route, split), ...]."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO export_batches (
                    release_id, export_dir, total_frames, tier1_count,
                    tier2_count, ls_tasks_count, manifest_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    release_id,
                    export_dir,
                    total_frames,
                    tier1_count,
                    tier2_count,
                    ls_tasks_count,
                    manifest_sha256,
                ),
            )
            conn.executemany(
                """
                INSERT INTO export_items (
                    release_id, frame_id, quality_tier, route, recommended_split
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [(release_id, fid, tier, route, split) for fid, tier, route, split in items],
            )