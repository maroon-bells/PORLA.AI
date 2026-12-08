import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Otherwise Ultralytics pip-installs packages when an upload is unreadable, and goes online.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")


def _int(name, default):
    return int(os.getenv(name, default))


def _float(name, default):
    return float(os.getenv(name, default))


def _path(name, default):
    return Path(os.getenv(name, "") or default)


def _optional(name, cast):
    value = os.getenv(name, "")
    return cast(value) if value else None


LANDMARKER_PATH = _path("LANDMARKER_PATH", ROOT / "models" / "face_landmarker.task")
WEIGHTS_PATH = _path("WEIGHTS_PATH", ROOT / "models" / "head_a.pt")
GRADER_PATH = _path("GRADER_PATH", ROOT / "models" / "grader.pt")
GRADER_ENSEMBLE = _path("GRADER_ENSEMBLE", ROOT / "models" / "grader.json")
# off | advise | decide. Four ConvNeXt models cost seconds on CPU, and the grader is
# measured on clinical side views only, so it does not run unless asked.
GRADER = os.getenv("GRADER", "off")

# Unset: the confidence chosen in the detector's metadata JSON, else 0.05.
CONFIDENCE = _optional("CONFIDENCE", float)
# Unset: Ultralytics predicts at the size the checkpoint was trained at.
DETECTOR_IMGSZ = _optional("DETECTOR_IMGSZ", int)

MAX_UPLOAD_BYTES = _int("MAX_UPLOAD_BYTES", 12 * 1024 * 1024)
MAX_PIXELS = _int("MAX_PIXELS", 40_000_000)
MAX_CAPTURES = 5
MAX_BODY_BYTES = MAX_UPLOAD_BYTES * MAX_CAPTURES + 1024 * 1024

WEB_DIR = _path("WEB_DIR", ROOT / "web")

ANALYSE_LIMIT = _int("ANALYSE_LIMIT", 30)
POSE_LIMIT = _int("POSE_LIMIT", 600)
RECOMMEND_LIMIT = _int("RECOMMEND_LIMIT", 10)
RATE_WINDOW = _float("RATE_WINDOW", 60.0)
MAX_CLIENTS = _int("MAX_CLIENTS", 10_000)
REDIS_URL = os.getenv("REDIS_URL", "")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
RECOMMEND_MODEL = os.getenv("RECOMMEND_MODEL", "google/gemini-2.5-flash")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
NARRATIVE_MODEL = os.getenv("NARRATIVE_MODEL", "claude-opus-5-5")
NARRATIVE_TIMEOUT = _float("NARRATIVE_TIMEOUT", 30.0)
NARRATIVE_LIMIT = _int("NARRATIVE_LIMIT", 10)

_DEFAULT_ORIGINS = "http://localhost:3000,http://localhost:5173,http://localhost:8080"
CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip()
]

HOST = os.getenv("HOST", "127.0.0.1")
DEMO_PORT = _int("DEMO_PORT", 7860)

# Set when the demo is served under a sub-path rather than at a host root.
DEMO_ROOT_PATH = os.getenv("DEMO_ROOT_PATH", "")
