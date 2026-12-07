#!/usr/bin/env python3
"""fancam-maker GUI 서버. 사용법은 README.md 참고."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import fancam  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
CACHE_DIR = fancam.OUTPUT_DIR / ".cache"
RECENT_PATH = CACHE_DIR / "recent.json"
DEFAULT_SETTINGS = {
    "aspect": "9:16",
    "zoom": 1.5,
    "smooth": 0.35,
    "tracker": "sam2",
    "samModel": "sam2.1_s.pt",
    "samImgsz": 640,
    "stride": 2,
    "outputHeight": None,
}


# ---------------------------------------------------------------------------
# 백그라운드 작업 (작업용 영상 만들기, 추적, 렌더링)
# ---------------------------------------------------------------------------


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    kind: str
    label: str
    status: str = "running"  # running | done | error | cancelled
    progress: float = 0.0
    message: str = ""
    result: dict | None = None
    cancel_requested: bool = False
    started_at: float = field(default_factory=time.time)

    def report(self, fraction: float, message: str = "") -> None:
        if self.cancel_requested:
            raise JobCancelled()
        self.progress = max(0.0, min(1.0, fraction))
        if message:
            self.message = message

    def to_dict(self) -> dict:
        elapsed = time.time() - self.started_at
        remaining = None
        if self.status == "running" and self.progress > 0.02:
            remaining = elapsed * (1 - self.progress) / self.progress
        return {
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "result": self.result,
            "elapsedSeconds": elapsed,
            "remainingSeconds": remaining,
        }


current_job: Job | None = None
job_lock = threading.Lock()


def start_job(kind: str, label: str, work: Callable[[Job], dict | None]) -> Job:
    global current_job
    with job_lock:
        if current_job and current_job.status == "running":
            raise HTTPException(409, f"'{current_job.label}' 작업이 진행 중이에요. 끝나거나 취소한 뒤 다시 해 주세요.")
        job = Job(kind=kind, label=label)
        current_job = job

    def run() -> None:
        try:
            job.result = work(job)
            job.progress = 1.0
            job.status = "done"
        except JobCancelled:
            job.status = "cancelled"
            job.message = "취소했어요."
        except fancam.FancamError as error:
            job.status = "error"
            job.message = str(error)
        except Exception as error:  # 예상 못 한 오류도 화면에 보여 준다.
            traceback.print_exc()
            job.status = "error"
            job.message = f"오류가 났어요: {error}"

    threading.Thread(target=run, daemon=True).start()
    return job


# ---------------------------------------------------------------------------
# 작업 세션 (열려 있는 영상 하나)
# ---------------------------------------------------------------------------


@dataclass
class Session:
    source_path: Path
    work_id: str
    work_path: Path
    fps: float
    frame_count: int
    width: int
    height: int
    project: dict

    @property
    def project_path(self) -> Path:
        return CACHE_DIR / f"{self.work_id}_project.json"

    @property
    def track_cache_path(self) -> Path:
        return CACHE_DIR / f"{self.work_id}_track.json"

    def save_project(self) -> None:
        self.project_path.write_text(json.dumps(self.project, ensure_ascii=False, indent=2))

    def track_settings(self) -> fancam.TrackSettings:
        settings = self.project["settings"]
        return fancam.TrackSettings(
            tracker=settings["tracker"],
            sam_model=settings["samModel"],
            sam_imgsz=int(settings["samImgsz"]),
            stride=int(settings["stride"]),
        )

    def anchors(self) -> list[tuple[int, list[float]]]:
        return sorted((anchor["frame"], anchor["box"]) for anchor in self.project["anchors"])

    def hidden_ranges(self) -> list[tuple[int, int]]:
        return [(hide["start"], hide["end"]) for hide in self.project["hides"]]

    def frame_range(self) -> tuple[int, int]:
        return self.project["range"]["start"], self.project["range"]["end"]

    def to_dict(self) -> dict:
        return {
            "sourcePath": str(self.source_path),
            "name": self.source_path.name,
            "workId": self.work_id,
            "mediaUrl": f"/media/work?v={self.work_id}",
            "fps": self.fps,
            "frameCount": self.frame_count,
            "width": self.width,
            "height": self.height,
            "project": self.project,
        }


current_session: Session | None = None


def require_session() -> Session:
    if current_session is None:
        raise HTTPException(400, "먼저 영상을 열어 주세요.")
    return current_session


def make_work_id(source_path: Path) -> str:
    stat = source_path.stat()
    fingerprint = f"{source_path}:{stat.st_size}:{stat.st_mtime}"
    return f"{source_path.stem}_{hashlib.sha1(fingerprint.encode()).hexdigest()[:8]}"


def probe_video(source_path: Path) -> dict:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate:format=duration", "-of", "json", str(source_path),
        ],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        raise fancam.FancamError("영상 정보를 읽을 수 없어요. 영상 파일이 맞는지 확인해 주세요.")
    info = json.loads(probe.stdout)
    if not info.get("streams"):
        raise fancam.FancamError("영상 트랙이 없는 파일이에요.")
    numerator, _, denominator = info["streams"][0].get("avg_frame_rate", "30/1").partition("/")
    frame_rate = float(numerator) / float(denominator or 1) if float(denominator or 1) else 30.0
    return {"fps": max(1, round(frame_rate or 30)), "duration": float(info["format"].get("duration", 0))}


def prepare_work_clip(source_path: Path, work_path: Path, job: Job) -> None:
    """브라우저 재생·추적·크롭이 모두 같은 프레임을 보도록, 프레임레이트가 일정한 H.264 영상으로 한 번 바꿔 둔다."""
    if work_path.exists():
        return
    probe = probe_video(source_path)
    fps = probe["fps"]
    partial_path = work_path.with_suffix(".partial.mp4")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostats", "-progress", "pipe:1",
        "-i", str(source_path),
        "-map", "0:v:0", "-map", "0:a:0?",
        "-vf", f"fps={fps}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-g", str(fps), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
        str(partial_path),
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            if line.startswith("out_time_us=") and probe["duration"] > 0:
                processed_seconds = int(line.split("=")[1].strip() or 0) / 1_000_000
                job.report(processed_seconds / probe["duration"], "작업용 영상 만드는 중")
    except JobCancelled:
        process.kill()
        partial_path.unlink(missing_ok=True)
        raise
    process.wait()
    if process.returncode != 0:
        partial_path.unlink(missing_ok=True)
        raise fancam.FancamError(f"영상 변환에 실패했어요: {process.stderr.read().strip()[:300]}")
    partial_path.rename(work_path)


def load_project(session_project_path: Path, frame_count: int) -> dict:
    project = {"anchors": [], "hides": [], "range": {"start": 0, "end": frame_count}, "settings": {}}
    if session_project_path.exists():
        project.update(json.loads(session_project_path.read_text()))
    project["settings"] = {**DEFAULT_SETTINGS, **project.get("settings", {})}
    return project


def remember_recent(source_path: Path) -> None:
    recent = load_recent()
    recent = [str(source_path)] + [path for path in recent if path != str(source_path)]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RECENT_PATH.write_text(json.dumps(recent[:10], ensure_ascii=False))


def load_recent() -> list[str]:
    if not RECENT_PATH.exists():
        return []
    return [path for path in json.loads(RECENT_PATH.read_text()) if Path(path).exists()]


# ---------------------------------------------------------------------------
# 추적 결과 → 화면에 그릴 계획 (박스, 크롭 위치, 프레임별 상태)
# ---------------------------------------------------------------------------

# 프레임 상태 문자: d=추적됨, l=놓침, h=숨김, n=아직 추적 안 함, x=작업 구간 밖
STATE_DETECTED, STATE_LOST, STATE_HIDDEN, STATE_UNTRACKED, STATE_OUTSIDE = "d", "l", "h", "n", "x"


def compute_plan(session: Session) -> dict:
    range_start, range_end = session.frame_range()
    states = np.full(session.frame_count, STATE_OUTSIDE)
    states[range_start:range_end] = STATE_UNTRACKED
    anchors = session.anchors()
    plan = {
        "states": "",
        "boxes": None,
        "windows": None,
        "crop": None,
        "problems": {"lost": [], "jumps": []},
        "needsTracking": False,
        "untrackedFrames": 0,
    }
    if not anchors:
        plan["states"] = "".join(states)
        return plan

    settings = session.track_settings()
    tracked_boxes, missing_segments = fancam.track_segments(
        session.work_path, anchors, range_end, settings, session.track_cache_path, track_missing=False
    )
    anchor_frames = {frame for frame, _ in anchors}
    hidden_ranges = session.hidden_ranges()
    tracked_boxes = fancam.remove_hidden_ranges(tracked_boxes, hidden_ranges, anchor_frames)

    stride = settings.stride if settings.tracker == "sam2" else 1
    for frame_index, box in tracked_boxes.items():
        if range_start <= frame_index < range_end:
            covered_end = min(range_end, frame_index + stride)
            states[frame_index:covered_end] = STATE_LOST if box is None else STATE_DETECTED
    for frame_index in fancam.expand_detected_frames(tracked_boxes, stride, session.frame_count):
        if range_start <= frame_index < range_end:
            states[frame_index] = STATE_DETECTED
    for hide_start, hide_end in hidden_ranges:
        hidden_slice = states[max(range_start, hide_start) : min(range_end, hide_end + 1)]
        hidden_slice[hidden_slice != STATE_OUTSIDE] = STATE_HIDDEN
    for segment_start, segment_end in missing_segments:
        states[segment_start:segment_end] = STATE_UNTRACKED

    lost_ranges, jump_frames = fancam.find_tracking_problems(
        tracked_boxes, anchor_frames, hidden_ranges, session.fps
    )
    plan["problems"] = {"lost": lost_ranges, "jumps": jump_frames}
    plan["needsTracking"] = bool(missing_segments)
    plan["untrackedFrames"] = sum(segment_end - segment_start for segment_start, segment_end in missing_segments)
    plan["states"] = "".join(states)

    if not any(box is not None for box in tracked_boxes.values()):
        return plan
    boxes = fancam.fill_missing_boxes(tracked_boxes, session.frame_count)
    project_settings = session.project["settings"]
    range_windows, crop_width, crop_height = fancam.plan_crop_windows(
        boxes[range_start:range_end], session.width, session.height,
        fancam.parse_aspect_ratio(project_settings["aspect"]),
        float(project_settings["zoom"]), float(project_settings["smooth"]), session.fps,
    )
    windows = np.zeros((session.frame_count, 2), dtype=int)
    windows[range_start:range_end] = range_windows
    windows[:range_start] = range_windows[0]
    windows[range_end:] = range_windows[-1]
    plan["boxes"] = boxes.round().astype(int).tolist()
    plan["windows"] = windows.tolist()
    plan["crop"] = {"width": crop_width, "height": crop_height}
    return plan


# ---------------------------------------------------------------------------
# 사람 찾기 (화면 클릭)
# ---------------------------------------------------------------------------

detector_model = None
detector_lock = threading.Lock()


def detect_people_in_image(image: np.ndarray) -> list[list[float]]:
    global detector_model
    from ultralytics import YOLO

    with detector_lock:
        if detector_model is None:
            detector_model = YOLO(fancam.model_path(fancam.DETECTOR_MODEL))
        result = detector_model.predict(
            image, classes=[fancam.PERSON_CLASS_ID], conf=0.25, device=fancam.pick_device(), verbose=False
        )[0]
    return result.boxes.xyxy.cpu().numpy().tolist()


def pick_box_at_point(person_boxes: list[list[float]], point_x: float, point_y: float) -> list[float] | None:
    """클릭한 점을 감싸는 사람 중 가장 작은 박스(앞에 겹친 사람)를 고른다."""
    containing_boxes = [
        box for box in person_boxes if box[0] <= point_x <= box[2] and box[1] <= point_y <= box[3]
    ]
    if not containing_boxes:
        return None
    return min(containing_boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))


def decode_data_url_image(data_url: str) -> np.ndarray:
    _, _, encoded = data_url.partition(",")
    image_bytes = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "화면 이미지를 읽지 못했어요.")
    return image


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

app = FastAPI(title="fancam-maker")


class OpenRequest(BaseModel):
    path: str


class PickRequest(BaseModel):
    image: str
    x: float
    y: float


class ProjectUpdate(BaseModel):
    anchors: list[dict]
    hides: list[dict]
    range: dict
    settings: dict


class RenderRequest(BaseModel):
    outputHeight: int | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/recent")
def list_recent_videos() -> dict:
    return {"recent": load_recent()}


@app.post("/api/choose-file")
def choose_file() -> dict:
    """macOS 파일 선택 창을 띄운다."""
    script = 'POSIX path of (choose file with prompt "직캠을 만들 영상을 고르세요" of type {"public.movie"})'
    chooser = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if chooser.returncode != 0:
        return {"path": None}
    return {"path": chooser.stdout.strip()}


@app.post("/api/open")
def open_video(request: OpenRequest) -> dict:
    source_path = Path(request.path).expanduser().resolve()
    if not source_path.is_file():
        raise HTTPException(400, f"파일을 찾을 수 없어요: {source_path}")

    def work(job: Job) -> dict:
        global current_session
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        work_id = make_work_id(source_path)
        work_path = CACHE_DIR / f"{work_id}.mp4"
        prepare_work_clip(source_path, work_path, job)
        video_info = fancam.read_video_info(work_path)
        project_path = CACHE_DIR / f"{work_id}_project.json"
        current_session = Session(
            source_path=source_path,
            work_id=work_id,
            work_path=work_path,
            fps=video_info["fps"],
            frame_count=video_info["frame_count"],
            width=video_info["width"],
            height=video_info["height"],
            project=load_project(project_path, video_info["frame_count"]),
        )
        current_session.save_project()
        remember_recent(source_path)
        return {"workId": work_id}

    return start_job("open", f"{source_path.name} 여는 중", work).to_dict()


@app.get("/api/session")
def get_session() -> dict:
    return {"session": current_session.to_dict() if current_session else None}


@app.get("/api/plan")
def get_plan() -> dict:
    return compute_plan(require_session())


@app.get("/media/work")
def work_media() -> FileResponse:
    session = require_session()
    return FileResponse(session.work_path, media_type="video/mp4")


@app.post("/api/pick")
def pick_person(request: PickRequest) -> dict:
    require_session()
    image = decode_data_url_image(request.image)
    person_boxes = detect_people_in_image(image)
    box = pick_box_at_point(person_boxes, request.x, request.y)
    if box is None:
        raise HTTPException(
            422, "그 위치에서 사람을 찾지 못했어요. 사람 몸 가운데를 클릭하거나, 드래그해서 박스를 직접 그려 주세요."
        )
    return {"box": [round(value, 1) for value in box]}


@app.put("/api/project")
def update_project(update: ProjectUpdate) -> dict:
    session = require_session()
    last_frame = session.frame_count - 1
    range_start = int(np.clip(update.range.get("start", 0), 0, last_frame))
    range_end = int(np.clip(update.range.get("end", session.frame_count), range_start + 1, session.frame_count))
    anchors = {}
    for anchor in update.anchors:
        anchor_frame = int(np.clip(anchor["frame"], 0, last_frame))
        anchors[anchor_frame] = {"frame": anchor_frame, "box": [float(value) for value in anchor["box"]]}
    hides = []
    for hide in update.hides:
        hide_start, hide_end = sorted((int(hide["start"]), int(hide["end"])))
        hides.append({"start": max(0, hide_start), "end": min(last_frame, hide_end)})

    session.project = {
        "anchors": sorted(anchors.values(), key=lambda anchor: anchor["frame"]),
        "hides": sorted(hides, key=lambda hide: hide["start"]),
        "range": {"start": range_start, "end": range_end},
        "settings": {**DEFAULT_SETTINGS, **update.settings},
    }
    session.save_project()
    return {"project": session.project, "plan": compute_plan(session)}


@app.post("/api/track")
def track() -> dict:
    session = require_session()
    if not session.project["anchors"]:
        raise HTTPException(400, "먼저 화면에서 대상을 클릭해 주세요.")

    def work(job: Job) -> dict:
        _, range_end = session.frame_range()

        def on_progress(done_frames: int, total_frames: int) -> None:
            job.report(done_frames / max(1, total_frames), f"{done_frames}/{total_frames} 프레임 추적 중")

        job.report(0, "모델 불러오는 중")
        fancam.track_segments(
            session.work_path, session.anchors(), range_end, session.track_settings(),
            session.track_cache_path, on_progress=on_progress,
        )
        return {}

    return start_job("track", "추적", work).to_dict()


@app.post("/api/render")
def render(request: RenderRequest) -> dict:
    session = require_session()
    plan = compute_plan(session)
    if plan["windows"] is None:
        raise HTTPException(400, "먼저 추적을 해 주세요.")

    def work(job: Job) -> dict:
        range_start, range_end = session.frame_range()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = fancam.OUTPUT_DIR / f"{session.source_path.stem}_fancam_{timestamp}.mp4"
        windows = np.array(plan["windows"])
        crop = plan["crop"]

        def on_progress(done_frames: int, total_frames: int) -> None:
            job.report(done_frames / max(1, total_frames), f"{done_frames}/{total_frames} 프레임 렌더링 중")

        try:
            fancam.render_fancam(
                session.work_path, output_path, windows, crop["width"], crop["height"],
                request.outputHeight or session.project["settings"].get("outputHeight"), session.fps,
                None, np.array(plan["boxes"]), set(), 0.0,
                frame_range=(range_start, range_end), on_progress=on_progress,
            )
        except JobCancelled:
            output_path.unlink(missing_ok=True)
            raise
        return {"path": str(output_path), "url": f"/files/{output_path.name}", "name": output_path.name}

    return start_job("render", "직캠 만들기", work).to_dict()


@app.get("/api/job")
def get_job() -> dict:
    return {"job": current_job.to_dict() if current_job else None}


@app.post("/api/cancel")
def cancel_job() -> dict:
    if current_job and current_job.status == "running":
        current_job.cancel_requested = True
    return get_job()


@app.get("/files/{file_name}")
def output_file(file_name: str) -> FileResponse:
    file_path = (fancam.OUTPUT_DIR / file_name).resolve()
    if file_path.parent != fancam.OUTPUT_DIR.resolve() or not file_path.is_file():
        raise HTTPException(404, "파일이 없어요.")
    return FileResponse(file_path)


@app.post("/api/reveal")
def reveal_in_finder(request: OpenRequest) -> dict:
    file_path = Path(request.path).resolve()
    if file_path.parent != fancam.OUTPUT_DIR.resolve() or not file_path.exists():
        raise HTTPException(404, "파일이 없어요.")
    subprocess.run(["open", "-R", str(file_path)])
    return {}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="fancam-maker GUI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    arguments = parser.parse_args()

    address = f"http://127.0.0.1:{arguments.port}"
    print(f"fancam-maker GUI: {address}  (종료: Ctrl+C)")
    if not arguments.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(address)).start()
    uvicorn.run(app, host="127.0.0.1", port=arguments.port, log_level="warning")


if __name__ == "__main__":
    main()
