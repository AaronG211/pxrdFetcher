from __future__ import annotations

import csv
import json
import shutil
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable

from pxrd_types import RunResult

PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_ROOT = PROJECT_ROOT / ".runs"

RUN_DIR_NAMES = {
    "inputs": "inputs",
    "detected_pages": "detected_pages",
    "graph_pages": "detected_pages/graph_pages",
    "graph_crops": "graph_crops",
    "digitized_data": "digitized_data",
    "replots": "replots",
    "qa": "qa",
}


def generate_run_id() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}_{uuid.uuid4().hex[:8]}"


def create_run_workspace(run_id: str | None = None) -> Path:
    run = run_id or generate_run_id()
    workspace = RUNS_ROOT / run
    workspace.mkdir(parents=True, exist_ok=True)
    for rel in RUN_DIR_NAMES.values():
        (workspace / rel).mkdir(parents=True, exist_ok=True)
    return workspace


def get_run_path(workspace: Path, key: str) -> Path:
    if key not in RUN_DIR_NAMES:
        raise KeyError(f"Unknown run path key: {key}")
    return workspace / RUN_DIR_NAMES[key]


def copy_input_files(input_paths: Iterable[Path], workspace: Path) -> list[Path]:
    inputs_dir = get_run_path(workspace, "inputs")
    copied: list[Path] = []
    for src in input_paths:
        dst = inputs_dir / src.name
        if dst.exists():
            stem = src.stem
            suffix = src.suffix
            i = 1
            while True:
                candidate = inputs_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    dst = candidate
                    break
                i += 1
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def write_detected_pages_csv(csv_path: Path, rows: list[tuple[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pdf", "pages"])
        writer.writerows(rows)


def save_run_manifest(run_result: RunResult) -> Path:
    manifest_path = Path(run_result.workspace) / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(run_result.to_dict(), f, indent=2, ensure_ascii=False)
    return manifest_path


def load_run_manifest(workspace: Path) -> RunResult:
    manifest_path = workspace / "manifest.json"
    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return RunResult.from_dict(payload)


def build_artifacts_zip(workspace: Path, zip_name: str = "artifacts.zip") -> Path:
    out_zip = workspace / zip_name
    if out_zip.exists():
        out_zip.unlink()

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in workspace.rglob("*"):
            if path == out_zip:
                continue
            if path.is_dir():
                continue
            arcname = path.relative_to(workspace)
            zf.write(path, arcname=arcname)

    return out_zip


def iter_graph_crop_pairs(crop_manifest_path: Path) -> list[tuple[Path, Path]]:
    with open(crop_manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    out: list[tuple[Path, Path]] = []
    for page in payload.get("pages", []):
        for crop in page.get("crops", []):
            graph_png = Path(crop["crop_image"])
            crop_json = Path(crop["crop_json"])
            if graph_png.exists() and crop_json.exists():
                out.append((graph_png, crop_json))
    return out
