#!/usr/bin/env python3
"""여러 명이 나오는 영상에서 한 사람만 따라가며 크롭하는 직캠 생성기(fancam-maker). 사용법은 README.md 참고."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"
MODELS_DIR = PROJECT_DIR / "models"
PERSON_CLASS_ID = 0
DETECTOR_MODEL = "yolo11m.pt"


class FancamError(Exception):
    """사용자에게 그대로 보여 줄 수 있는 오류."""


@dataclass
class TrackSettings:
    tracker: str = "sam2"
    sam_model: str = "sam2.1_s.pt"
    sam_imgsz: int = 640
    stride: int = 2
    retrack: bool = False

    def cache_params(self, clip_path: Path) -> dict:
        params = asdict(self)
        params.pop("retrack")
        return {"clip": str(clip_path), **params}


# 진행률 콜백: (처리한 프레임 수, 전체 프레임 수)
ProgressCallback = Callable[[int, int], None]


# ---------------------------------------------------------------------------
# 공통 유틸
# ---------------------------------------------------------------------------


def model_path(model_name: str) -> str:
    """모델 파일을 models/ 에 모아 둔다. 없으면 ultralytics가 그 경로로 내려받는다."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODELS_DIR / model_name)


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def run_ffmpeg(arguments: list[str]) -> None:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments]
    subprocess.run(command, check=True)


def read_video_info(video_path: Path) -> dict:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FancamError(f"영상을 열 수 없습니다: {video_path}")
    info = {
        "fps": capture.get(cv2.CAP_PROP_FPS) or 30.0,
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()
    return info


def read_first_frame(video_path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    success, frame = capture.read()
    capture.release()
    if not success:
        raise FancamError(f"첫 프레임을 읽을 수 없습니다: {video_path}")
    return frame


def read_frame_at(video_path: Path, frame_index: int) -> np.ndarray:
    # 코덱에 따라 seek 가 부정확할 수 있어 처음부터 순서대로 넘긴다.
    capture = cv2.VideoCapture(str(video_path))
    for _ in range(frame_index):
        if not capture.grab():
            break
    success, frame = capture.read()
    capture.release()
    if not success:
        raise FancamError(f"{frame_index}번째 프레임을 읽을 수 없습니다. 시간이 영상 길이를 넘지 않는지 확인하세요.")
    return frame


def clip_offset_seconds(arguments: argparse.Namespace) -> float:
    return arguments.start or 0.0


def video_time_to_clip_frame(seconds: float, arguments: argparse.Namespace, fps: float) -> int:
    """원본 영상 기준 시간을 작업 구간(clip) 안의 프레임 번호로 바꾼다."""
    return int(round((seconds - clip_offset_seconds(arguments)) * fps))


def clip_frame_to_video_time(frame_index: int, arguments: argparse.Namespace, fps: float) -> float:
    return clip_offset_seconds(arguments) + frame_index / fps


def format_time_tag(seconds: float | None) -> str:
    return "none" if seconds is None else f"{seconds:g}"


def prepare_clip(video_path: Path, start_seconds: float | None, end_seconds: float | None) -> Path:
    """구간이 지정되면 그 구간만 고화질로 잘라 둔다. 추적과 크롭이 같은 프레임을 보게 하기 위함."""
    if start_seconds is None and end_seconds is None:
        return video_path

    cache_dir = OUTPUT_DIR / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    clip_name = f"{video_path.stem}_{format_time_tag(start_seconds)}-{format_time_tag(end_seconds)}.mp4"
    clip_path = cache_dir / clip_name
    if clip_path.exists() and clip_path.stat().st_mtime > video_path.stat().st_mtime:
        return clip_path

    print(f"구간 잘라내는 중: {start_seconds or 0}s ~ {end_seconds or '끝'}s")
    trim_arguments: list[str] = []
    if start_seconds is not None:
        trim_arguments += ["-ss", str(start_seconds)]
    if end_seconds is not None:
        trim_arguments += ["-to", str(end_seconds)]
    run_ffmpeg(
        [
            *trim_arguments,
            "-i", str(video_path),
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k",
            str(clip_path),
        ]
    )
    return clip_path


def detect_people(frame: np.ndarray) -> list[list[float]]:
    from ultralytics import YOLO

    detector = YOLO(model_path(DETECTOR_MODEL))
    result = detector.predict(frame, classes=[PERSON_CLASS_ID], conf=0.3, device=pick_device(), verbose=False)[0]
    person_boxes = result.boxes.xyxy.cpu().numpy().tolist()
    # 왼쪽부터 번호를 붙이면 미리보기에서 찾기 쉽다.
    person_boxes.sort(key=lambda box: (box[0] + box[2]) / 2)
    return person_boxes


def box_iou(first_box, second_box) -> float:
    left = max(first_box[0], second_box[0])
    top = max(first_box[1], second_box[1])
    right = min(first_box[2], second_box[2])
    bottom = min(first_box[3], second_box[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = (first_box[2] - first_box[0]) * (first_box[3] - first_box[1])
    second_area = (second_box[2] - second_box[0]) * (second_box[3] - second_box[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 1단계: 대상 고르기
# ---------------------------------------------------------------------------


def select_paths(video_path: Path, at_seconds: float | None = None) -> tuple[Path, Path]:
    suffix = "" if at_seconds is None else f"_at{at_seconds:g}"
    base_name = f"{video_path.stem}_select{suffix}"
    return OUTPUT_DIR / f"{base_name}.jpg", OUTPUT_DIR / f"{base_name}.json"


def draw_numbered_boxes(frame: np.ndarray, person_boxes: list[list[float]]) -> np.ndarray:
    canvas = frame.copy()
    thickness = max(2, frame.shape[0] // 400)
    font_scale = max(0.8, frame.shape[0] / 700)
    for number, box in enumerate(person_boxes, start=1):
        left, top, right, bottom = (int(value) for value in box)
        cv2.rectangle(canvas, (left, top), (right, bottom), (0, 220, 255), thickness)
        label = str(number)
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        label_top = max(0, top - label_height - 12)
        cv2.rectangle(canvas, (left, label_top), (left + label_width + 12, label_top + label_height + 12), (0, 220, 255), -1)
        cv2.putText(
            canvas, label, (left + 6, label_top + label_height + 6),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness, cv2.LINE_AA,
        )
    return canvas


def command_select(arguments: argparse.Namespace) -> None:
    video_path = Path(arguments.video).expanduser().resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clip_path = prepare_clip(video_path, arguments.start, arguments.end)
    if arguments.at is None:
        frame = read_first_frame(clip_path)
    else:
        fps = read_video_info(clip_path)["fps"]
        frame_index = video_time_to_clip_frame(arguments.at, arguments, fps)
        if frame_index <= 0:
            raise FancamError("--at 은 --start 보다 뒤 시점이어야 합니다.")
        frame = read_frame_at(clip_path, frame_index)

    if arguments.draw:
        print("창에서 대상을 드래그로 감싸고 Enter(또는 Space)를 누르세요. 취소는 c.")
        left, top, width, height = cv2.selectROI("fancam: 대상 선택", frame, showCrosshair=True)
        cv2.destroyAllWindows()
        if width == 0 or height == 0:
            raise FancamError("선택이 취소되었습니다.")
        person_boxes = [[float(left), float(top), float(left + width), float(top + height)]]
    else:
        person_boxes = detect_people(frame)
        if not person_boxes:
            raise FancamError("사람을 찾지 못했습니다. --start 로 다른 시점을 고르거나 --draw 로 직접 지정하세요.")

    image_path, json_path = select_paths(video_path, arguments.at)
    cv2.imwrite(str(image_path), draw_numbered_boxes(frame, person_boxes))
    json_path.write_text(
        json.dumps(
            {"start": arguments.start, "end": arguments.end, "at": arguments.at, "boxes": person_boxes}, indent=2
        )
    )
    print(f"사람 {len(person_boxes)}명을 찾았습니다.")
    print(f"미리보기: {image_path}")
    if arguments.at is None:
        print(f"다음 단계: fancam.py crop {arguments.video} --target <번호>" + time_arguments_hint(arguments))
    else:
        print(f"다음 단계: crop 명령에 --fix {arguments.at:g}:<번호> 를 추가하세요.")


def time_arguments_hint(arguments: argparse.Namespace) -> str:
    hint = ""
    if arguments.start is not None:
        hint += f" --start {arguments.start:g}"
    if arguments.end is not None:
        hint += f" --end {arguments.end:g}"
    return hint


# ---------------------------------------------------------------------------
# 2단계: 추적
# ---------------------------------------------------------------------------


# 추적 결과는 {프레임 번호: 박스 또는 None} 형태다. None 은 그 프레임을 봤지만 대상을 못 찾았다는 뜻.
TrackedBoxes = dict[int, "list[float] | None"]


def track_with_sam2(
    clip_path: Path, initial_box: list[float], model_name: str, image_size: int, frame_stride: int,
    on_frame: Callable[[int], None] | None = None,
) -> TrackedBoxes:
    from ultralytics.models.sam import SAM2VideoPredictor

    predictor = SAM2VideoPredictor(
        overrides=dict(
            task="segment", mode="predict", model=model_path(model_name), imgsz=image_size, conf=0.25,
            vid_stride=frame_stride, device=pick_device(), save=False, verbose=False,
        )
    )
    tracked_boxes: TrackedBoxes = {}
    started_at = time.time()
    for result_index, result in enumerate(predictor(source=str(clip_path), bboxes=[initial_box], stream=True)):
        frame_index = result_index * frame_stride
        tracked_boxes[frame_index] = mask_to_box(result)
        if on_frame:
            on_frame(frame_index)
        else:
            print_progress(result_index + 1, started_at)
    if not on_frame:
        print()
    return tracked_boxes


def mask_to_box(result) -> list[float] | None:
    if result.masks is None or len(result.masks.data) == 0:
        return None
    mask = result.masks.data[0].cpu().numpy() > 0.5
    rows = np.where(mask.any(axis=1))[0]
    columns = np.where(mask.any(axis=0))[0]
    if len(rows) == 0:
        return None
    # 마스크가 원본 해상도와 다를 수 있어 비율로 환산한다.
    original_height, original_width = result.orig_shape
    scale_y = original_height / mask.shape[0]
    scale_x = original_width / mask.shape[1]
    return [
        float(columns[0] * scale_x), float(rows[0] * scale_y),
        float((columns[-1] + 1) * scale_x), float((rows[-1] + 1) * scale_y),
    ]


def track_with_yolo(
    clip_path: Path, initial_box: list[float], on_frame: Callable[[int], None] | None = None
) -> TrackedBoxes:
    from ultralytics import YOLO

    detector = YOLO(model_path(DETECTOR_MODEL))
    tracked_boxes: TrackedBoxes = {}
    target_track_id: int | None = None
    last_box = initial_box
    started_at = time.time()
    results = detector.track(
        source=str(clip_path), classes=[PERSON_CLASS_ID], conf=0.25, persist=True,
        stream=True, device=pick_device(), verbose=False,
    )
    for frame_index, result in enumerate(results):
        if on_frame:
            on_frame(frame_index)
        else:
            print_progress(frame_index + 1, started_at)
        tracked_boxes[frame_index] = None
        if result.boxes is None or result.boxes.id is None:
            continue
        boxes = result.boxes.xyxy.cpu().numpy().tolist()
        track_ids = result.boxes.id.int().cpu().tolist()

        matched_box = None
        if target_track_id in track_ids:
            matched_box = boxes[track_ids.index(target_track_id)]
        else:
            # 대상 ID를 놓쳤으면 마지막 위치와 가장 많이 겹치는 사람으로 갈아탄다.
            overlaps = [box_iou(last_box, box) for box in boxes]
            best_index = int(np.argmax(overlaps))
            minimum_overlap = 0.3 if target_track_id is None else 0.2
            if overlaps[best_index] >= minimum_overlap:
                target_track_id = track_ids[best_index]
                matched_box = boxes[best_index]

        if matched_box is not None:
            tracked_boxes[frame_index] = matched_box
            last_box = matched_box
    if not on_frame:
        print()
    return tracked_boxes


def print_progress(processed_frames: int, started_at: float) -> None:
    elapsed = time.time() - started_at
    speed = processed_frames / elapsed if elapsed > 0 else 0
    print(f"\r추적 중: {processed_frames}프레임 처리 ({speed:.1f} fps)", end="", flush=True)


def write_segment_clip(clip_path: Path, start_frame: int, end_frame: int, segment_path: Path) -> None:
    """clip 의 [start_frame, end_frame) 구간을 따로 저장한다. 크롭 때와 같은 디코더(OpenCV)로 읽어 프레임 번호를 맞춘다."""
    segment_path.parent.mkdir(parents=True, exist_ok=True)
    video_info = read_video_info(clip_path)
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{video_info['width']}x{video_info['height']}",
            "-r", f"{video_info['fps']}", "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-pix_fmt", "yuv420p",
            str(segment_path),
        ],
        stdin=subprocess.PIPE,
    )
    capture = cv2.VideoCapture(str(clip_path))
    for _ in range(start_frame):
        capture.grab()
    for _ in range(end_frame - start_frame):
        success, frame = capture.read()
        if not success:
            break
        encoder.stdin.write(frame.tobytes())
    capture.release()
    encoder.stdin.close()
    encoder.wait()


def find_cached_segment(cached_segments: list[dict], start_frame: int, end_frame: int, box, params: dict):
    """추적은 앞에서 뒤로만 진행되므로, 같은 시작점에서 더 길게 추적해 둔 결과가 있으면 앞부분을 그대로 쓴다."""
    for segment in cached_segments:
        if (
            segment["start"] == start_frame
            and segment["end"] >= end_frame
            and segment["box"] == box
            and segment["params"] == params
        ):
            return {frame: box for frame, box in segment["boxes"] if frame < end_frame}
    return None


def segment_bounds(anchors: list[tuple[int, list[float]]], end_frame: int) -> list[tuple[int, int, list[float]]]:
    """지정 시점마다 [시작, 다음 지정 시점) 구간을 만든다."""
    bounds = []
    for anchor_index, (start_frame, anchor_box) in enumerate(anchors):
        if start_frame >= end_frame:
            break
        is_last_anchor = anchor_index + 1 == len(anchors)
        segment_end = end_frame if is_last_anchor else min(end_frame, anchors[anchor_index + 1][0])
        bounds.append((start_frame, segment_end, anchor_box))
    return bounds


def track_segments(
    clip_path: Path, anchors: list[tuple[int, list[float]]], end_frame: int,
    settings: TrackSettings, cache_path: Path,
    on_progress: ProgressCallback | None = None, track_missing: bool = True,
) -> tuple[TrackedBoxes, list[tuple[int, int]]]:
    """지정 시점마다 구간을 나눠, 각 구간을 그 시점에 지정한 박스에서부터 새로 추적한다.

    track_missing=False 면 캐시에 있는 구간만 모으고, 추적이 필요한 구간 목록을 함께 돌려준다.
    """
    params = settings.cache_params(clip_path)
    cached_segments: list[dict] = []
    if cache_path.exists() and not settings.retrack:
        cached_segments = json.loads(cache_path.read_text()).get("segments", [])

    bounds = segment_bounds(anchors, end_frame)
    missing_segments = [
        (start_frame, segment_end)
        for start_frame, segment_end, anchor_box in bounds
        if find_cached_segment(cached_segments, start_frame, segment_end, anchor_box, params) is None
    ]
    total_missing_frames = sum(segment_end - start_frame for start_frame, segment_end in missing_segments)
    finished_frames = 0

    tracked_boxes: TrackedBoxes = {}
    for segment_index, (start_frame, segment_end, anchor_box) in enumerate(bounds):
        segment_label = f"구간 {segment_index + 1}/{len(bounds)} (프레임 {start_frame}~{segment_end - 1})"
        segment_boxes = find_cached_segment(cached_segments, start_frame, segment_end, anchor_box, params)
        if segment_boxes is not None:
            print(f"{segment_label}: 이전 추적 결과 재사용")
        elif not track_missing:
            continue
        else:
            print(f"{segment_label}: 추적 시작")
            frame_count = read_video_info(clip_path)["frame_count"]
            if start_frame == 0 and segment_end >= frame_count:
                segment_path = clip_path
            else:
                segment_path = cache_path.parent / f"segment_{start_frame}_{segment_end}.mp4"
                write_segment_clip(clip_path, start_frame, segment_end, segment_path)

            on_frame = None
            if on_progress:
                def on_frame(local_frame: int, base=finished_frames) -> None:
                    on_progress(base + local_frame, total_missing_frames)

            try:
                if settings.tracker == "sam2":
                    local_boxes = track_with_sam2(
                        segment_path, anchor_box, settings.sam_model, settings.sam_imgsz, settings.stride, on_frame
                    )
                else:
                    local_boxes = track_with_yolo(segment_path, anchor_box, on_frame)
            finally:
                if segment_path != clip_path:
                    segment_path.unlink(missing_ok=True)
            finished_frames += segment_end - start_frame

            segment_boxes = {
                start_frame + local_frame: box
                for local_frame, box in local_boxes.items()
                if start_frame + local_frame < segment_end
            }
            cached_segments.append(
                {
                    "start": start_frame, "end": segment_end, "box": anchor_box, "params": params,
                    "boxes": sorted(segment_boxes.items()),
                }
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"segments": cached_segments}))

        # 지정한 시점의 박스는 사람이 직접 확인한 것이므로 그대로 쓴다.
        segment_boxes[start_frame] = anchor_box
        tracked_boxes.update(segment_boxes)

    remaining_segments = missing_segments if not track_missing else []
    return tracked_boxes, remaining_segments


def remove_hidden_ranges(
    tracked_boxes: TrackedBoxes, hidden_ranges: list[tuple[int, int]], anchor_frames: set[int]
) -> TrackedBoxes:
    """대상이 화면 밖에 있던 구간은 추적 결과를 버린다. 카메라는 앞뒤 위치 사이를 부드럽게 이동한다.

    --fix 로 직접 지정한 시점은 --hide 구간 경계에 걸려도 남긴다.
    """
    visible_boxes: TrackedBoxes = {}
    for frame_index, box in tracked_boxes.items():
        is_hidden = frame_index not in anchor_frames and any(
            range_start <= frame_index <= range_end for range_start, range_end in hidden_ranges
        )
        visible_boxes[frame_index] = None if is_hidden else box
    return visible_boxes


def find_tracking_problems(
    tracked_boxes: TrackedBoxes, anchor_frames: set[int], hidden_ranges: list[tuple[int, int]], fps: float,
) -> tuple[list[tuple[int, int]], list[int]]:
    """박스가 갑자기 튀었거나(다른 사람으로 넘어갔을 가능성) 대상을 놓친 시점을 찾는다.

    반환: (놓친 구간 [(시작, 끝)], 튄 프레임 목록). 튄 프레임은 1초 안에 몰려 있으면 하나로 합친다.
    """

    def is_hidden(frame_index: int) -> bool:
        return any(range_start <= frame_index <= range_end for range_start, range_end in hidden_ranges)

    lost_ranges: list[tuple[int, int]] = []
    lost_run_start: int | None = None
    previous_frame: int | None = None
    previous_box = None
    jump_frames: list[int] = []

    for frame_index in sorted(tracked_boxes):
        box = tracked_boxes[frame_index]
        if box is None:
            if lost_run_start is None and not is_hidden(frame_index):
                lost_run_start = frame_index
            continue
        if lost_run_start is not None:
            lost_ranges.append((lost_run_start, frame_index))
            lost_run_start = None

        crosses_hidden_range = previous_frame is not None and any(
            previous_frame < range_end and frame_index > range_start for range_start, range_end in hidden_ranges
        )
        if previous_box is not None and frame_index not in anchor_frames and not crosses_hidden_range:
            previous_height = previous_box[3] - previous_box[1]
            current_height = box[3] - box[1]
            center_distance = np.hypot(
                (box[0] + box[2] - previous_box[0] - previous_box[2]) / 2,
                (box[1] + box[3] - previous_box[1] - previous_box[3]) / 2,
            )
            gap_seconds = (frame_index - previous_frame) / fps
            allowed_distance = (0.5 if gap_seconds <= 0.25 else 1.0) * previous_height
            size_ratio = max(current_height, previous_height) / max(1.0, min(current_height, previous_height))
            if center_distance > allowed_distance or size_ratio > 1.7:
                jump_frames.append(frame_index)
        previous_frame = frame_index
        previous_box = box
    if lost_run_start is not None and previous_frame is not None:
        lost_ranges.append((lost_run_start, max(tracked_boxes)))

    minimum_lost_frames = max(1, int(0.3 * fps))
    meaningful_lost_ranges = [
        (range_start, range_end) for range_start, range_end in lost_ranges if range_end - range_start >= minimum_lost_frames
    ]
    merged_jump_frames: list[int] = []
    for frame_index in jump_frames:
        if merged_jump_frames and frame_index - merged_jump_frames[-1] < fps:
            continue
        merged_jump_frames.append(frame_index)
    return meaningful_lost_ranges, merged_jump_frames


def report_tracking_problems(
    tracked_boxes: TrackedBoxes, anchor_frames: set[int], hidden_ranges: list[tuple[int, int]],
    arguments: argparse.Namespace, fps: float,
) -> None:
    def video_time(frame_index: int) -> str:
        return f"{clip_frame_to_video_time(frame_index, arguments, fps):.1f}s"

    lost_ranges, jump_frames = find_tracking_problems(tracked_boxes, anchor_frames, hidden_ranges, fps)
    if not jump_frames and not lost_ranges:
        print("추적 경고 없음.")
        return
    print()
    print("확인이 필요한 시점 (--debug 영상에서 확인하세요)")
    for range_start, range_end in lost_ranges:
        print(f"  - {video_time(range_start)} ~ {video_time(range_end)}: 대상을 놓침")
    for frame_index in jump_frames:
        print(f"  - {video_time(frame_index)}: 박스가 갑자기 튐 (다른 사람으로 넘어갔을 수 있음)")
    print("  다른 사람으로 넘어갔다면: select --at <대상이 다시 잘 보이는 시간> 후 crop 에 --fix <시간>:<번호> 추가")
    print("  대상이 화면 밖에 있던 구간은: crop 에 --hide <시작>-<끝> 추가")
    print()


# ---------------------------------------------------------------------------
# 3단계: 크롭 경로 계산
# ---------------------------------------------------------------------------


def fill_missing_boxes(tracked_boxes: TrackedBoxes, frame_count: int) -> np.ndarray:
    found_boxes = {index: box for index, box in tracked_boxes.items() if box is not None}
    if not found_boxes:
        raise FancamError("추적에 실패했습니다. 다른 시작 시점이나 --draw 로 다시 시도해 보세요.")
    known_indices = np.array(sorted(found_boxes))
    known_boxes = np.array([found_boxes[index] for index in known_indices])
    all_indices = np.arange(frame_count)
    return np.stack(
        [np.interp(all_indices, known_indices, known_boxes[:, column]) for column in range(4)], axis=1
    )


def gaussian_smooth(values: np.ndarray, sigma_frames: float) -> np.ndarray:
    if sigma_frames < 0.5:
        return values
    radius = int(sigma_frames * 3)
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets**2) / (2 * sigma_frames**2))
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plan_crop_windows(
    boxes: np.ndarray, frame_width: int, frame_height: int, aspect_ratio: float,
    zoom: float, smooth_seconds: float, fps: float,
) -> tuple[np.ndarray, int, int]:
    person_heights = boxes[:, 3] - boxes[:, 1]
    # 앉거나 숙였을 때 화면이 들썩이지 않도록, 서 있을 때 키를 기준으로 크기를 고정한다.
    reference_height = float(np.percentile(person_heights, 90))
    crop_height = min(frame_height, reference_height * zoom)
    crop_width = crop_height * aspect_ratio
    if crop_width > frame_width:
        crop_width = frame_width
        crop_height = crop_width / aspect_ratio
    crop_width = int(crop_width) // 2 * 2
    crop_height = int(crop_height) // 2 * 2

    sigma_frames = smooth_seconds * fps
    center_x = gaussian_smooth((boxes[:, 0] + boxes[:, 2]) / 2, sigma_frames)
    center_y = gaussian_smooth((boxes[:, 1] + boxes[:, 3]) / 2, sigma_frames)

    left = np.clip(center_x - crop_width / 2, 0, frame_width - crop_width)
    top = np.clip(center_y - crop_height / 2, 0, frame_height - crop_height)
    return np.stack([left, top], axis=1).round().astype(int), crop_width, crop_height


# ---------------------------------------------------------------------------
# 4단계: 렌더링
# ---------------------------------------------------------------------------


def render_fancam(
    clip_path: Path, output_path: Path, windows: np.ndarray, crop_width: int, crop_height: int,
    output_height: int | None, fps: float, debug_path: Path | None, raw_boxes: np.ndarray,
    detected_frames: set[int], time_offset_seconds: float,
    frame_range: tuple[int, int] | None = None, on_progress: ProgressCallback | None = None,
) -> None:
    first_frame, end_frame = frame_range or (0, len(windows))
    audio_trim_arguments: list[str] = []
    if frame_range:
        audio_trim_arguments = ["-ss", f"{first_frame / fps:.4f}", "-t", f"{(end_frame - first_frame) / fps:.4f}"]

    if output_height:
        output_width = int(round(output_height * crop_width / crop_height)) // 2 * 2
        output_height = output_height // 2 * 2
    else:
        output_width, output_height = crop_width, crop_height

    encoder = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{output_width}x{output_height}", "-r", f"{fps}",
            "-i", "-",
            *audio_trim_arguments,
            "-i", str(clip_path),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
    )

    debug_encoder = None
    debug_scale = 1.0
    if debug_path:
        capture_info = read_video_info(clip_path)
        debug_scale = min(1.0, 1280 / capture_info["width"])
        debug_width = int(capture_info["width"] * debug_scale) // 2 * 2
        debug_height = int(capture_info["height"] * debug_scale) // 2 * 2
        debug_encoder = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{debug_width}x{debug_height}", "-r", f"{fps}",
                "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                str(debug_path),
            ],
            stdin=subprocess.PIPE,
        )

    capture = cv2.VideoCapture(str(clip_path))
    for _ in range(first_frame):
        capture.grab()
    frame_index = first_frame
    last_window_index = len(windows) - 1
    while frame_index < end_frame:
        success, frame = capture.read()
        if not success:
            break
        left, top = windows[min(frame_index, last_window_index)]
        cropped = frame[top : top + crop_height, left : left + crop_width]
        if (output_width, output_height) != (crop_width, crop_height):
            interpolation = cv2.INTER_LANCZOS4 if output_height > crop_height else cv2.INTER_AREA
            cropped = cv2.resize(cropped, (output_width, output_height), interpolation=interpolation)
        encoder.stdin.write(np.ascontiguousarray(cropped).tobytes())

        if debug_encoder:
            overlay = frame.copy()
            box = raw_boxes[min(frame_index, last_window_index)].astype(int)
            # 노란색: 실제로 추적된 위치, 빨간색: 놓쳤거나 --hide 라서 앞뒤로 이어 붙인 위치
            box_color = (0, 220, 255) if frame_index in detected_frames else (60, 60, 255)
            cv2.rectangle(overlay, tuple(box[:2]), tuple(box[2:]), box_color, 3)
            cv2.rectangle(overlay, (left, top), (left + crop_width, top + crop_height), (80, 255, 80), 4)
            overlay = cv2.resize(overlay, (debug_width, debug_height), interpolation=cv2.INTER_AREA)
            time_label = f"{time_offset_seconds + frame_index / fps:.1f}s"
            cv2.putText(overlay, time_label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(overlay, time_label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
            debug_encoder.stdin.write(overlay.tobytes())

        frame_index += 1
        if on_progress:
            try:
                on_progress(frame_index - first_frame, end_frame - first_frame)
            except BaseException:
                # 취소되면 인코딩 중이던 ffmpeg 를 정리하고 그대로 넘긴다.
                capture.release()
                for process in (encoder, debug_encoder):
                    if process:
                        process.kill()
                raise
        elif frame_index % 30 == 0:
            print(f"\r렌더링 중: {frame_index - first_frame}/{end_frame - first_frame}프레임", end="", flush=True)
    if not on_progress:
        print()
    capture.release()

    for process in (encoder, debug_encoder):
        if process:
            process.stdin.close()
            process.wait()
    if encoder.returncode != 0:
        raise FancamError("ffmpeg 인코딩에 실패했습니다.")


# ---------------------------------------------------------------------------
# crop 명령
# ---------------------------------------------------------------------------


def parse_aspect_ratio(text: str) -> float:
    width_part, height_part = text.split(":")
    return float(width_part) / float(height_part)


def load_selected_box(
    video_path: Path, arguments: argparse.Namespace, at_seconds: float | None, target_number: int | None
) -> list[float]:
    _, json_path = select_paths(video_path, at_seconds)
    at_hint = "" if at_seconds is None else f" --at {at_seconds:g}"
    if not json_path.exists():
        raise FancamError(f"먼저 select{at_hint} 명령으로 미리보기를 만드세요." + (" (또는 --box 지정)" if not at_hint else ""))
    selection = json.loads(json_path.read_text())
    if selection["start"] != arguments.start or selection["end"] != arguments.end:
        raise FancamError(
            f"select{at_hint} 때와 --start/--end 가 다릅니다. "
            f"(select: start={selection['start']}, end={selection['end']}) 같은 값으로 다시 실행하세요."
        )
    boxes = selection["boxes"]
    if target_number is None and len(boxes) == 1:
        target_number = 1
    if target_number is None or not 1 <= target_number <= len(boxes):
        raise FancamError(f"select{at_hint} 미리보기의 1~{len(boxes)} 중 번호를 지정하세요.")
    return boxes[target_number - 1]


def resolve_anchors(
    arguments: argparse.Namespace, video_path: Path, fps: float, frame_count: int
) -> list[tuple[int, list[float]]]:
    """추적을 (다시) 시작할 지점들: 맨 처음 + --fix 로 지정한 시점들."""
    if arguments.box:
        initial_box = [float(value) for value in arguments.box.split(",")]
    else:
        initial_box = load_selected_box(video_path, arguments, None, arguments.target)
    anchors = {0: initial_box}

    for fix_text in arguments.fix or []:
        try:
            time_text, number_text = fix_text.split(":")
            fix_seconds, fix_number = float(time_text), int(number_text)
        except ValueError:
            raise FancamError(f"--fix 형식이 잘못됐습니다: {fix_text} (예: --fix 47.5:2)")
        fix_frame = video_time_to_clip_frame(fix_seconds, arguments, fps)
        if not 0 < fix_frame < frame_count:
            raise FancamError(f"--fix {fix_text}: 작업 구간 밖의 시간입니다.")
        anchors[fix_frame] = load_selected_box(video_path, arguments, fix_seconds, fix_number)
    return sorted(anchors.items())


def resolve_hidden_ranges(arguments: argparse.Namespace, fps: float) -> list[tuple[int, int]]:
    hidden_ranges = []
    for hide_text in arguments.hide or []:
        try:
            start_text, end_text = hide_text.split("-")
            hidden_ranges.append(
                (
                    video_time_to_clip_frame(float(start_text), arguments, fps),
                    video_time_to_clip_frame(float(end_text), arguments, fps),
                )
            )
        except ValueError:
            raise FancamError(f"--hide 형식이 잘못됐습니다: {hide_text} (예: --hide 41-47.5)")
    return hidden_ranges


def command_crop(arguments: argparse.Namespace) -> None:
    if shutil.which("ffmpeg") is None:
        raise FancamError("ffmpeg 가 필요합니다: brew install ffmpeg")

    video_path = Path(arguments.video).expanduser().resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clip_path = prepare_clip(video_path, arguments.start, arguments.end)
    video_info = read_video_info(clip_path)
    fps, frame_count = video_info["fps"], video_info["frame_count"]
    anchors = resolve_anchors(arguments, video_path, fps, frame_count)
    hidden_ranges = resolve_hidden_ranges(arguments, fps)

    print(f"추적 방식: {arguments.tracker}, 장치: {pick_device()}, 총 {frame_count}프레임")
    track_cache_path = OUTPUT_DIR / ".cache" / f"{clip_path.stem}_track.json"
    settings = TrackSettings(
        tracker=arguments.tracker, sam_model=arguments.sam_model, sam_imgsz=arguments.sam_imgsz,
        stride=arguments.stride, retrack=arguments.retrack,
    )
    tracked_boxes, _ = track_segments(clip_path, anchors, frame_count, settings, track_cache_path)
    anchor_frames = {frame for frame, _ in anchors}
    tracked_boxes = remove_hidden_ranges(tracked_boxes, hidden_ranges, anchor_frames)
    report_tracking_problems(tracked_boxes, anchor_frames, hidden_ranges, arguments, fps)

    boxes = fill_missing_boxes(tracked_boxes, frame_count)
    detected_frames = expand_detected_frames(tracked_boxes, arguments.stride, frame_count)
    windows, crop_width, crop_height = plan_crop_windows(
        boxes, video_info["width"], video_info["height"], parse_aspect_ratio(arguments.aspect),
        arguments.zoom, arguments.smooth, video_info["fps"],
    )
    print(f"크롭 크기: {crop_width}x{crop_height} (원본 {video_info['width']}x{video_info['height']})")

    output_path = Path(arguments.output) if arguments.output else OUTPUT_DIR / f"{video_path.stem}_fancam.mp4"
    debug_path = OUTPUT_DIR / f"{video_path.stem}_debug.mp4" if arguments.debug else None
    render_fancam(
        clip_path, output_path, windows, crop_width, crop_height, arguments.height,
        fps, debug_path, boxes, detected_frames, clip_offset_seconds(arguments),
    )
    print(f"완성: {output_path}")
    if debug_path:
        print(f"확인용 영상: {debug_path}")
        print("  노란 박스=추적된 위치, 빨간 박스=놓쳤거나 --hide 구간이라 이어 붙인 위치, 초록 박스=크롭 영역")


def expand_detected_frames(tracked_boxes: TrackedBoxes, stride: int, frame_count: int) -> set[int]:
    """stride 로 건너뛴 사이 프레임도 앞뒤가 모두 잡혔으면 잡힌 것으로 본다 (확인용 영상 색 표시용)."""
    detected_frames = set()
    for frame_index, box in tracked_boxes.items():
        if box is None:
            continue
        next_box = tracked_boxes.get(frame_index + stride)
        span = stride if next_box is not None else 1
        detected_frames.update(range(frame_index, min(frame_count, frame_index + span)))
    return detected_frames


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="여러 명이 나오는 영상에서 한 사람만 따라가는 직캠 만들기")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_time_options(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("video", help="원본 영상 경로")
        subparser.add_argument("--start", type=float, help="시작 시점(초). 이 시점에 대상이 보여야 함")
        subparser.add_argument("--end", type=float, help="끝 시점(초)")

    select_parser = subparsers.add_parser("select", help="첫 프레임에서 사람마다 번호를 붙인 미리보기 만들기")
    add_time_options(select_parser)
    select_parser.add_argument("--at", type=float, help="이 시간(초)의 미리보기를 만든다. crop 의 --fix 용")
    select_parser.add_argument("--draw", action="store_true", help="자동 검출 대신 창에서 직접 드래그해 지정")
    select_parser.set_defaults(handler=command_select)

    crop_parser = subparsers.add_parser("crop", help="지정한 사람을 따라가며 크롭")
    add_time_options(crop_parser)
    crop_parser.add_argument("--target", type=int, help="select 미리보기의 번호")
    crop_parser.add_argument("--box", help="직접 지정할 박스 x1,y1,x2,y2 (select 대신)")
    crop_parser.add_argument(
        "--fix", action="append", metavar="시간:번호",
        help="이 시간부터 select --at 미리보기의 해당 번호로 다시 추적 (여러 번 사용 가능)",
    )
    crop_parser.add_argument(
        "--hide", action="append", metavar="시작-끝",
        help="대상이 화면 밖에 있던 구간(초). 추적 결과를 버리고 앞뒤 위치를 이어 붙임 (여러 번 사용 가능)",
    )
    crop_parser.add_argument("--tracker", choices=["sam2", "yolo"], default="sam2", help="추적 방식 (기본 sam2)")
    crop_parser.add_argument("--sam-model", default="sam2.1_s.pt", help="SAM 2 모델 (t/s/b/l, 기본 s)")
    crop_parser.add_argument(
        "--sam-imgsz", type=int, default=640,
        help="SAM 2 입력 해상도 (기본 640). 1024는 더 정밀하지만 M1에서 약 5배 느림",
    )
    crop_parser.add_argument("--stride", type=int, default=2, help="SAM 2 추적 간격 프레임 수 (기본 2, 사이는 보간)")
    crop_parser.add_argument("--aspect", default="9:16", help="출력 비율 (기본 9:16 세로)")
    crop_parser.add_argument("--zoom", type=float, default=1.5, help="사람 키 대비 화면 높이 배율 (기본 1.5)")
    crop_parser.add_argument("--smooth", type=float, default=0.35, help="카메라 부드러움(초). 클수록 느긋하게 따라감")
    crop_parser.add_argument("--height", type=int, help="출력 세로 해상도 (예: 1920). 기본은 크롭 크기 그대로")
    crop_parser.add_argument("--output", help="출력 파일 경로")
    crop_parser.add_argument("--debug", action="store_true", help="추적 상태를 표시한 확인용 영상도 생성")
    crop_parser.add_argument("--retrack", action="store_true", help="캐시를 무시하고 다시 추적")
    crop_parser.set_defaults(handler=command_crop)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    try:
        arguments.handler(arguments)
    except FancamError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    sys.exit(main())
