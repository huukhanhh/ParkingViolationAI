"""Runtime package discovery, ZIP extraction, manifest validation, and ParkingAI loader."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA_DIR = WORKSPACE_ROOT / "local_data"
EXTRACTED_RUNTIME_ROOT = LOCAL_DATA_DIR / "runtime_extracted"

SUPPORTED_SCHEMA_VERSION = 1
REQUIRED_OCR_PROFILES = ("international", "vietnam")
REQUIRED_BASE_FILES = ("runtime_manifest.json", "parkingai_alpr.py")


@dataclass
class RuntimeValidationResult:
    valid: bool
    runtime_dir: Path | None = None
    source_label: str = ""
    manifest: dict[str, Any] = field(default_factory=dict)
    training_config: dict[str, Any] = field(default_factory=dict)
    dataset_manifest: dict[str, Any] = field(default_factory=dict)
    plates_manifest: dict[str, Any] = field(default_factory=dict)
    profile: str = "unknown"
    is_smoke: bool = False
    schema_version: Any = None
    ocr_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sha256_checks: dict[str, bool] = field(default_factory=dict)


def detect_hardware() -> dict[str, Any]:
    """Detect CPU / CUDA GPU availability without crashing if torch fails."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "gpu_count": 0,
        "default_device": "cpu",
        "device_options": ["cpu"],
        "label": "CPU (không phát hiện GPU CUDA)",
    }
    try:
        import torch

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            name = torch.cuda.get_device_name(0)
            info.update(
                {
                    "cuda_available": True,
                    "gpu_name": name,
                    "gpu_count": count,
                    "default_device": "0",
                    "device_options": ["0", "cpu"],
                    "label": f"GPU CUDA: {name} (hỗ trợ cả CPU)",
                }
            )
    except Exception as exc:  # pragma: no cover - defensive
        info["label"] = f"CPU (không kiểm tra được CUDA: {exc})"
    return info


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Safely extract a ZIP archive preventing Zip Slip and locating runtime root."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_target = target_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (resolved_target / member.filename).resolve()
            if not str(dest).startswith(str(resolved_target)):
                raise ValueError(f"Đường dẫn không hợp lệ trong tệp ZIP: {member.filename}")
        zf.extractall(resolved_target)

    # Locate the folder containing runtime_manifest.json (either root or nested 1-2 levels)
    if (resolved_target / "runtime_manifest.json").is_file():
        return resolved_target

    candidates = sorted(resolved_target.rglob("runtime_manifest.json"))
    if candidates:
        return candidates[0].parent

    # Fallback: if there is a single top-level directory, return it so missing files are reported accurately
    children = [p for p in resolved_target.iterdir() if p.is_dir() and not p.name.startswith("__MACOSX")]
    if len(children) == 1:
        return children[0]
    return resolved_target


def extract_runtime_zip(zip_path: Path, force: bool = False) -> Path:
    """Extract a ParkingAI runtime ZIP into local_data/runtime_extracted/."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp ZIP: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Tệp không phải định dạng ZIP hợp lệ: {zip_path.name}")

    file_hash = _sha256_file(zip_path)[:10]
    extract_dir = EXTRACTED_RUNTIME_ROOT / f"{zip_path.stem}_{file_hash}"
    marker = extract_dir / ".extract_complete"

    if marker.is_file() and not force:
        root_hint = marker.read_text(encoding="utf-8").strip()
        hint_path = Path(root_hint)
        if hint_path.is_dir():
            return hint_path

    runtime_root = _safe_extract_zip(zip_path, extract_dir)
    marker.write_text(str(runtime_root), encoding="utf-8")
    return runtime_root


def save_uploaded_runtime_zip(file_bytes: bytes, filename: str) -> Path:
    """Persist an uploaded runtime ZIP locally and extract it."""
    upload_dir = LOCAL_DATA_DIR / "runtime_zips"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = upload_dir / safe_name
    dest.write_bytes(file_bytes)
    return extract_runtime_zip(dest)


def discover_runtime_sources(workspace_root: Path | None = None) -> list[dict[str, Any]]:
    """Find candidate ZIP files and extracted runtime folders in the workspace."""
    root = Path(workspace_root) if workspace_root else WORKSPACE_ROOT
    sources: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    candidate_zips = [
        root / "ParkingAI_ALPR_Runtime.zip",
        root / "alpr_international" / "ParkingAI_ALPR_Runtime.zip",
    ]
    for extra_zip in sorted(root.glob("*Runtime*.zip")):
        if extra_zip not in candidate_zips:
            candidate_zips.append(extra_zip)
    for extra_zip in sorted((root / "alpr_international").glob("*.zip")) if (root / "alpr_international").is_dir() else []:
        if extra_zip not in candidate_zips:
            candidate_zips.append(extra_zip)

    for zpath in candidate_zips:
        if zpath.is_file():
            key = str(zpath.resolve())
            if key not in seen_paths:
                seen_paths.add(key)
                sources.append(
                    {
                        "kind": "zip",
                        "path": zpath,
                        "label": f"Gói ZIP: {zpath.relative_to(root)}",
                    }
                )

    candidate_dirs = [
        root / "ParkingAI_ALPR_Runtime",
        root / "alpr_international" / "ParkingAI_ALPR_Runtime",
    ]
    for dpath in candidate_dirs:
        if dpath.is_dir():
            key = str(dpath.resolve())
            if key not in seen_paths:
                seen_paths.add(key)
                sources.append(
                    {
                        "kind": "dir",
                        "path": dpath,
                        "label": f"Thư mục đã giải nén: {dpath.relative_to(root)}",
                    }
                )

    return sources


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def validate_runtime_dir(
    runtime_dir: Path,
    source_label: str = "",
    verify_sha256: bool = False,
) -> RuntimeValidationResult:
    """Validate runtime_manifest.json, required files, OCR profiles, and smoke/full status."""
    root = Path(runtime_dir)
    res = RuntimeValidationResult(
        valid=False,
        runtime_dir=root,
        source_label=source_label or str(root),
    )

    if not root.is_dir():
        res.errors.append(f"Thư mục gói model không tồn tại: {root}")
        return res

    for fname in REQUIRED_BASE_FILES:
        if not (root / fname).is_file():
            res.missing_files.append(fname)

    manifest_path = root / "runtime_manifest.json"
    if not manifest_path.is_file():
        res.errors.append("Thiếu tệp runtime_manifest.json trong gói model.")
        return res

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        res.errors.append(f"Không đọc được runtime_manifest.json (lỗi JSON): {exc}")
        return res

    res.manifest = manifest
    res.training_config = _read_optional_json(root / "training_config.json")
    res.dataset_manifest = _read_optional_json(root / "dataset_manifest.json")
    res.plates_manifest = _read_optional_json(root / "alpr" / "plates_manifest.json")

    schema = manifest.get("schema")
    res.schema_version = schema
    if schema != SUPPORTED_SCHEMA_VERSION:
        res.errors.append(
            f"Sai phiên bản schema của gói runtime: nhận schema={schema!r}, ứng dụng yêu cầu schema={SUPPORTED_SCHEMA_VERSION}."
        )

    profile = str(manifest.get("profile", "unknown")).strip()
    res.profile = profile
    if "smoke" in profile.lower():
        res.is_smoke = True
        res.warnings.append(
            f"Gói này thuộc lượt kiểm thử quy trình (profile='{profile}'). "
            "Kết quả chỉ dùng để kiểm tra luồng hoạt động, không phải trọng số huấn luyện đầy đủ."
        )
    elif profile.lower() != "full":
        res.warnings.append(f"Cấu hình gói không phải 'full' (profile='{profile}').")

    # Validate assets
    assets = manifest.get("assets")
    if not isinstance(assets, dict):
        res.errors.append("Thiếu mục 'assets' trong runtime_manifest.json.")
        assets = {}
    else:
        for key in ("vehicle", "plate", "ocr"):
            rel = assets.get(key)
            if not rel:
                res.errors.append(f"Thiếu khóa assets.{key} trong runtime_manifest.json.")
            else:
                if not (root / rel).is_file():
                    res.missing_files.append(str(rel))

    # Validate dual OCR profiles: international and vietnam
    ocr_profiles = manifest.get("ocr_profiles")
    if not isinstance(ocr_profiles, dict):
        res.errors.append(
            "Thiếu mục 'ocr_profiles' trong runtime_manifest.json. "
            "Gói cần có hai cấu hình OCR: 'international' và 'vietnam'."
        )
        ocr_profiles = {}
    else:
        res.ocr_profiles = ocr_profiles
        for prof_name in REQUIRED_OCR_PROFILES:
            prof_cfg = ocr_profiles.get(prof_name)
            if not isinstance(prof_cfg, dict):
                res.errors.append(
                    f"Thiếu cấu hình OCR '{prof_name}' trong runtime_manifest.json (cần đủ cả 'international' và 'vietnam')."
                )
                continue
            ocr_file = prof_cfg.get("file")
            ocr_model = prof_cfg.get("model")
            if not ocr_file or not ocr_model:
                res.errors.append(
                    f"Cấu hình OCR '{prof_name}' thiếu trường 'file' hoặc 'model'."
                )
                continue
            if not (root / ocr_file).is_file():
                res.missing_files.append(str(ocr_file))

    # Deduplicate missing files preserving order
    res.missing_files = list(dict.fromkeys(res.missing_files))
    if res.missing_files:
        res.errors.append(
            "Thiếu tệp bắt buộc trong gói runtime: " + ", ".join(res.missing_files)
        )

    # Optional SHA-256 check on weights
    if verify_sha256 and isinstance(manifest.get("weights_sha256"), dict) and not res.missing_files:
        for key, expected_sha in manifest["weights_sha256"].items():
            rel = assets.get(key)
            if rel and (root / rel).is_file():
                actual = _sha256_file(root / rel)
                ok = actual.lower() == str(expected_sha).lower()
                res.sha256_checks[str(rel)] = ok
                if not ok:
                    res.warnings.append(f"SHA-256 của tệp {rel} không khớp runtime_manifest.json.")

    res.valid = len(res.errors) == 0
    return res


def validate_runtime_source(source_path: Path, verify_sha256: bool = False) -> RuntimeValidationResult:
    """Validate either a runtime ZIP file or an extracted runtime directory."""
    path = Path(source_path)
    if path.is_file() and path.suffix.lower() == ".zip":
        try:
            extracted = extract_runtime_zip(path)
        except Exception as exc:
            return RuntimeValidationResult(
                valid=False,
                source_label=path.name,
                errors=[f"Lỗi giải nén ZIP '{path.name}': {exc}"],
            )
        return validate_runtime_dir(
            extracted,
            source_label=f"ZIP: {path.name}",
            verify_sha256=verify_sha256,
        )
    return validate_runtime_dir(
        path,
        source_label=f"Thư mục: {path.name}",
        verify_sha256=verify_sha256,
    )


def load_parkingai_module(runtime_dir: Path):
    """Dynamically load parkingai_alpr.py directly from the verified runtime directory."""
    module_path = Path(runtime_dir) / "parkingai_alpr.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy parkingai_alpr.py tại {runtime_dir}")

    # Include hash of runtime_dir so switching packages reloads the exact package code
    mod_name = f"parkingai_runtime_{hashlib.md5(str(module_path.resolve()).encode()).hexdigest()[:10]}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(mod_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Không thể nạp module từ {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def create_parkingai_engine(
    runtime_dir: Path,
    *,
    polygon: list[tuple[float, float]] | list[list[float]] | None = None,
    zone_name: str = "cấm đỗ A",
    zones: list[dict] | None = None,
    dwell_seconds: float = 8.0,
    plate_profile: str = "international",
    device: str = "cpu",
    vehicle_imgsz: int = 320,
    vehicle_conf: float = 0.18,
    track_timeout: float = 2.5,
    check_point_mode: str = "center",
):
    """Create a fresh ParkingPipeline instance backed by the verified runtime package weights & ALPR."""
    from src.parking_pipeline import ParkingPipeline

    return ParkingPipeline(
        str(runtime_dir),
        polygon=polygon,
        zone_name=zone_name,
        zones=zones,
        dwell_seconds=float(dwell_seconds),
        plate_profile=plate_profile,
        device=device,
        vehicle_imgsz=int(vehicle_imgsz),
        vehicle_conf=float(vehicle_conf),
        track_timeout=float(track_timeout),
        check_point_mode=check_point_mode,
    )
