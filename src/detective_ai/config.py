"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    """An environment variable, or `default` when it is unset or blank.

    A deployment file that passes a variable through (`AGENT_MODEL=`)
    sets it to an empty string: that must not become an empty model name.
    """
    return (os.getenv(name) or "").strip() or default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # ── Groq LLM ──────────────────────────────────────────────
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(
        # llama-3.3-70b-versatile was retired by Groq; this is a current
        # free-tier model. GROQ_MODEL in .env / render.yaml overrides it.
        default_factory=lambda: _env("GROQ_MODEL", "qwen/qwen3.8-27b")
    )

    # ── Which model does which job ────────────────────────────
    # Groq's free limits (8,000 tokens/min, ~200,000 tokens/day) are PER
    # MODEL, so spreading the roles over different models multiplies the
    # budget and keeps the only vision-capable model free for video. Each
    # role falls back to the others automatically if its model is spent or
    # retired; GROQ_MODEL is the last resort for every text role.
    agent_model: str = field(
        default_factory=lambda: _env("AGENT_MODEL", "openai/gpt-oss-120b")
    )
    # A different model family from the investigator, so the critique is an
    # independent second opinion rather than the same model agreeing with itself.
    critic_model: str = field(
        default_factory=lambda: _env("CRITIC_MODEL", "qwen/qwen3.8-27b")
    )
    verifier_model: str = field(
        default_factory=lambda: _env("VERIFIER_MODEL", "openai/gpt-oss-20b")
    )
    qa_model: str = field(
        default_factory=lambda: _env("QA_MODEL", "")
        or _env("AGENT_MODEL", "openai/gpt-oss-120b")
    )

    # ── PostgreSQL + pgvector ─────────────────────────────────
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            "postgresql://detective:detective123@localhost:5432/detective_ai",
        )
    )

    # ── Application ───────────────────────────────────────────
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0"))
    app_port: int = field(default_factory=lambda: int(os.getenv("APP_PORT", "8000")))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    # ── CV Pipeline ───────────────────────────────────────────
    yolo_model: str = field(
        default_factory=lambda: _env("YOLO_MODEL", "yolov8n.pt")
    )
    yolo_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.5"))
    )
    reid_batch_size: int = field(
        default_factory=lambda: int(os.getenv("REID_BATCH_SIZE", "4"))
    )
    frame_extraction_fps: int = field(
        default_factory=lambda: int(os.getenv("FRAME_EXTRACTION_FPS", "2"))
    )

    # ── Vision captioning (semantic scene understanding) ──────
    vision_enabled: bool = field(
        default_factory=lambda: os.getenv("VISION_ENABLED", "true").lower()
        in ("1", "true", "yes")
    )
    vision_model: str = field(
        default_factory=lambda: _env("VISION_MODEL", "qwen/qwen3.8-27b")
    )
    # ── Video understanding (contact sheets of activity clips) ─
    # The timeline is divided into buckets of this many seconds; activity
    # is located per bucket and grouped into events.
    video_segment_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_SEGMENT_SECONDS", "4"))
    )
    # Frames shown to the vision model per clip, tiled into one image. An
    # image is a flat ~2,050-token charge against the rate limit whatever it
    # contains, so the sheet is filled: 16 frames cost the same as one.
    video_frames_per_segment: int = field(
        default_factory=lambda: int(os.getenv("VIDEO_FRAMES_PER_SEGMENT", "16"))
    )
    # How much activity one clip is planned to hold: this many seconds per
    # frame on its sheet (16 frames x 1.5 s = 24 s). Clips grow longer, and
    # their frames sparser, only when the recording has more activity than
    # the vision budget can cover at this density.
    video_seconds_per_tile: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_SECONDS_PER_TILE", "1.5"))
    )
    # Keep the uploaded file so Ask can look at the footage again and the
    # report can show frames. Deleted together with its case.
    video_keep_source: bool = field(
        default_factory=lambda: os.getenv("VIDEO_KEEP_SOURCE", "true").lower()
        in ("1", "true", "yes")
    )

    # ── Long-video pipeline (event-driven, CPU only) ──────────
    # Layer 1 runs on every sampled frame without any API call: motion
    # detection, plus the object detector only while something moves.
    # A frame counts as moving when this fraction of the picture changed...
    video_motion_threshold: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_MOTION_THRESHOLD", "0.004"))
    )
    # ...or when one connected moving region is at least this fraction of
    # the picture. This catches a small or distant subject (or someone
    # shifting while seated) that changes too little of the frame overall.
    video_motion_blob: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_MOTION_BLOB", "0.0008"))
    )
    video_detect_fps: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_DETECT_FPS", "1"))
    )
    # Periodic detector check during quiet stretches, so a person standing
    # still (who stops producing motion) is not missed entirely.
    video_idle_detect_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_IDLE_DETECT_SECONDS", "30"))
    )
    # Layer 2: activity separated by less than this is one event.
    video_event_gap_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_EVENT_GAP_SECONDS", "6"))
    )
    video_min_event_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_MIN_EVENT_SECONDS", "1"))
    )
    video_clip_max_seconds: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_CLIP_MAX_SECONDS", "120"))
    )
    # Layer 3: vision-model calls allowed per video. Each costs about 2,600
    # tokens against Groq's limits (a flat 2,050 for the image, plus the
    # prompt and the reply), which allows under three a minute and roughly
    # 75 a day. 30 calls take about 11 minutes and leave the rest of the
    # day's budget for a second video and for questions.
    video_vision_max_calls: int = field(
        default_factory=lambda: int(os.getenv("VIDEO_VISION_MAX_CALLS", "30"))
    )
    # Layer 4: clips are rolled up into periods of this length.
    video_period_minutes: float = field(
        default_factory=lambda: float(os.getenv("VIDEO_PERIOD_MINUTES", "30"))
    )
    # Text-only summarisation model. A different model from the vision one
    # so the summaries draw on a separate free-tier quota.
    video_summary_model: str = field(
        default_factory=lambda: _env("VIDEO_SUMMARY_MODEL", "openai/gpt-oss-20b")
    )
    # Fallback tokens-per-minute budget per model, used until Groq reports
    # the real limit in its response headers.
    groq_tpm_limit: int = field(
        default_factory=lambda: int(os.getenv("GROQ_TPM_LIMIT", "6000"))
    )

    # ── Ask (question answering) ──────────────────────────────
    # When the stored descriptions cannot answer a question about a moment
    # in a video, look at the frames of that moment again with the question.
    qa_visual_check: bool = field(
        default_factory=lambda: os.getenv("QA_VISUAL_CHECK", "true").lower()
        in ("1", "true", "yes")
    )

    # ── Agent Settings ────────────────────────────────────────
    max_investigation_rounds: int = field(
        default_factory=lambda: int(os.getenv("MAX_INVESTIGATION_ROUNDS", "3"))
    )
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
    )

    # ── Embeddings ────────────────────────────────────────────
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    embedding_dimension: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "384"))
    )

    # ── Paths ─────────────────────────────────────────────────
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)

    @property
    def cv_models_dir(self) -> Path:
        return self.project_root / "src" / "detective_ai" / "cv" / "models"

    @property
    def benchmarks_dir(self) -> Path:
        return self.project_root / "benchmarks" / "scenarios"

    @property
    def data_dir(self) -> Path:
        """Where the app writes: the SQLite fallback database and the kept
        footage. Set DATA_DIR to put it elsewhere (a mounted volume, in a
        container)."""
        return Path(os.getenv("DATA_DIR", "") or self.project_root / "data")

    @property
    def video_dir(self) -> Path:
        """Where ingested video files are kept (see VIDEO_KEEP_SOURCE)."""
        return Path(os.getenv("VIDEO_DIR", "") or self.data_dir / "videos")


# Singleton instance
settings = Settings()
