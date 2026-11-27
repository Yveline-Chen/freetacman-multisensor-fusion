"""Pinned FreeTacMan sources, demo-level splits, and synchronized sample caches."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
import urllib.parse
import urllib.request
import uuid

import numpy as np


REPO_ID = "OpenDriveLab/FreeTacMan"
REVISION = "030316fb41d6fa1e58cccb4bbe0f6fddbb932671"
TASKS = ("UsbPlug", "PullDrawer", "PourWater", "Stir", "WipeBoard", "Hammer", "Unzip", "SqueezeToothpaste")
REQUIRED_PARTS = ("camera1.mp4", "camera2.mp4", "camera3.mp4", "traj.csv")
FORCED_TRAIN = {f"UsbPlug_{number}" for number in range(100, 110)}
ROOT = Path(__file__).resolve().parents[2]
CAMERA_ORDER = ("camera3.mp4", "camera1.mp4", "camera2.mp4")
STATE_COLUMNS = ("TCP_pos_x", "TCP_pos_y", "TCP_pos_z", "quat_w", "quat_x", "quat_y", "quat_z", "gripper_distance")
SAMPLE_COUNT = 16


def write_json(path: Path, document: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def fetch_json(url: str, attempts: int = 4):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "FreeTacMan-fusion-coursework/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response), response.headers.get("Link", "")
        except (OSError, ValueError):
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2 ** attempt, 8))


def task_tree(task: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}/{task}?recursive=false&expand=false&limit=1000"
    entries = []
    while url:
        page, link = fetch_json(url)
        entries.extend(page)
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return entries


def make_inventory(workers: int = 8) -> dict:
    """List every complete source demo in the requested categories at one commit."""
    all_entries = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(task_tree, task): task for task in TASKS}
        for future in as_completed(futures):
            all_entries[futures[future]] = future.result()
    demos = []
    incomplete = []
    unrecognized = []
    for task in TASKS:
        by_demo = {}
        for entry in all_entries[task]:
            match = re.fullmatch(rf"{task}/{task}_(\d+)_(camera[123]\.mp4|traj\.csv)", entry.get("path", ""))
            if not match:
                unrecognized.append(entry.get("path"))
                continue
            number, part = match.groups()
            lfs = entry.get("lfs", {})
            by_demo.setdefault(int(number), {})[part] = {"path": entry["path"], "bytes": entry["size"], "sha256": lfs.get("oid"), "git_oid": entry.get("oid")}
        for number, files in sorted(by_demo.items()):
            demo = {"demo_id": f"{task}_{number}", "task": task, "label": TASKS.index(task), "number": number, "files": files}
            if set(files) != set(REQUIRED_PARTS):
                incomplete.append({**demo, "missing": sorted(set(REQUIRED_PARTS).difference(files))})
            elif any(not item["sha256"] or item["bytes"] <= 0 for item in files.values()):
                incomplete.append({**demo, "missing": ["valid LFS SHA-256 metadata"]})
            else:
                demo["bytes"] = sum(item["bytes"] for item in files.values())
                demo["source_signature"] = hashlib.sha256("|".join(files[part]["sha256"] for part in REQUIRED_PARTS).encode()).hexdigest()
                demos.append(demo)
    hash_owners = {}
    for demo in demos:
        for part, item in demo["files"].items():
            hash_owners.setdefault(item["sha256"], []).append({"demo_id": demo["demo_id"], "part": part, "task": demo["task"]})
    repeated = [{"sha256": digest, "occurrences": owners} for digest, owners in hash_owners.items() if len({item["demo_id"] for item in owners}) > 1]
    return {"repo_id": REPO_ID, "revision": REVISION, "tasks": list(TASKS), "complete_demos": demos, "incomplete_demos": incomplete, "unrecognized_paths": unrecognized, "repeated_source_hashes": repeated, "summary": {task: {"complete": sum(demo["task"] == task for demo in demos), "bytes": sum(demo["bytes"] for demo in demos if demo["task"] == task)} for task in TASKS}}


def duplicate_groups(inventory: dict) -> list[list[str]]:
    """Conservatively group demos sharing any byte-identical source file."""
    parents = {demo["demo_id"]: demo["demo_id"] for demo in inventory["complete_demos"]}

    def find(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name

    for repeated in inventory["repeated_source_hashes"]:
        names = sorted({item["demo_id"] for item in repeated["occurrences"]})
        for name in names[1:]:
            parents[find(name)] = find(names[0])
    groups = {}
    for name in parents:
        groups.setdefault(find(name), []).append(name)
    return sorted((sorted(names) for names in groups.values() if len(names) > 1), key=lambda names: names[0])


def freeze_splits(inventory: dict, per_class: int = 80, seed: int = 42) -> dict:
    if per_class not in (60, 80):
        raise ValueError("The preregistered cohort supports 80 demos/class or a documented 60-demo fallback.")
    counts = {80: (56, 12, 12), 60: (42, 9, 9)}[per_class]
    duplicate_sets = duplicate_groups(inventory)
    excluded = set()
    for group in duplicate_sets:
        forced = sorted(set(group).intersection(FORCED_TRAIN))
        if len(forced) > 1:
            raise ValueError(f"Multiple mandatory pilot demos are duplicates: {forced}")
        representative = forced[0] if forced else sorted(group, key=lambda item: (item.rsplit("_", 1)[0], int(item.rsplit("_", 1)[1])))[0]
        excluded.update(set(group).difference({representative}))
    members = []
    selected_bytes = 0
    for label, task in enumerate(TASKS):
        available = [demo for demo in inventory["complete_demos"] if demo["task"] == task and demo["demo_id"] not in excluded]
        forced = sorted([demo for demo in available if demo["demo_id"] in FORCED_TRAIN], key=lambda item: item["number"])
        if task == "UsbPlug" and {demo["demo_id"] for demo in forced} != FORCED_TRAIN:
            raise ValueError("The required UsbPlug_100–109 demonstrations must be complete and unique.")
        pool = [demo for demo in available if demo["demo_id"] not in FORCED_TRAIN]
        rng = random.Random(seed + label * 1009)
        rng.shuffle(pool)
        if len(forced) + len(pool) < per_class:
            raise ValueError(f"Not enough unique complete demonstrations for {task}")
        train_count, validation_count, test_count = counts
        train = forced + pool[:train_count - len(forced)]
        rest = pool[train_count - len(forced):per_class - len(forced)]
        by_split = {"train": train, "val": rest[:validation_count], "test": rest[validation_count:]}
        assert len(by_split["test"]) == test_count
        for split, demos in by_split.items():
            for demo in sorted(demos, key=lambda item: item["number"]):
                members.append({**demo, "split": split, "duplicate_group": demo["demo_id"]})
                selected_bytes += demo["bytes"]
    return {"repo_id": REPO_ID, "revision": REVISION, "seed": seed, "selection_rule": "Seeded sampling of complete unique demos; mandatory UsbPlug_100–109 in train; any shared exact source hash is conservatively deduplicated before selection.", "per_class": per_class, "counts_per_class": dict(zip(("train", "val", "test"), counts)), "tasks": list(TASKS), "forced_training_demos": sorted(FORCED_TRAIN), "duplicate_groups": duplicate_sets, "excluded_duplicate_demos": sorted(excluded), "source_bytes": selected_bytes, "demos": members}


def select_demos(manifest: dict, pilot: bool = False) -> list[dict]:
    if not pilot:
        return manifest["demos"]
    selected = []
    for task in TASKS:
        training = sorted((demo for demo in manifest["demos"] if demo["task"] == task and demo["split"] == "train"), key=lambda demo: demo["number"])
        if task == "UsbPlug":
            training.sort(key=lambda demo: (demo["number"] not in (100, 101), demo["number"]))
        selected.extend(training[:2])
    return selected


def download_source(item: dict, raw_root: Path) -> dict:
    destination = raw_root / item["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == item["bytes"] and sha256_file(destination) == item["sha256"]:
        return {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"], "verified": True, "cached": True}
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{urllib.parse.quote(item['path'])}?download=true"
    temporary = destination.with_name(destination.name + ".part." + uuid.uuid4().hex)
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "FreeTacMan-fusion-coursework/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
            actual = sha256_file(temporary)
            if temporary.stat().st_size != item["bytes"] or actual != item["sha256"]:
                raise ValueError(f"Source byte size or SHA-256 mismatch: {item['path']}")
            temporary.replace(destination)
            return {"path": item["path"], "bytes": item["bytes"], "sha256": actual, "verified": True, "cached": False}
        except (OSError, ValueError):
            temporary.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 8))


def download_demos(demos: list[dict], raw_root: Path, report_path: Path, workers: int = 8) -> list[dict]:
    items = [item for demo in demos for item in demo["files"].values()]
    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_source, item, raw_root): item["path"] for item in items}
        for index, future in enumerate(as_completed(futures), 1):
            reports.append(future.result())
            if index % 20 == 0 or index == len(items):
                print(f"Verified {index}/{len(items)} source files", flush=True)
                write_json(report_path, {"repo_id": REPO_ID, "revision": REVISION, "files": sorted(reports, key=lambda item: item["path"]), "complete": index == len(items)})
    return reports


def uniform_indices(length: int, samples: int = SAMPLE_COUNT) -> np.ndarray:
    if length < samples:
        raise ValueError(f"Recording has only {length} entries; at least {samples} are required.")
    return np.rint(np.linspace(0, length - 1, samples)).astype(np.int64)


def relative_state(position: np.ndarray, quaternion_wxyz: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """Use raw-unit position/gripper offsets and initial-frame rotation vectors."""
    from scipy.spatial.transform import Rotation

    position = np.asarray(position, dtype=np.float64)
    quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if position.ndim != 2 or position.shape[1] != 3 or quaternion_wxyz.shape != (len(position), 4) or len(gripper) != len(position):
        raise ValueError("Invalid TCP, quaternion, or gripper shapes.")
    if not all(np.isfinite(array).all() for array in (position, quaternion_wxyz, gripper)):
        raise ValueError("Nonfinite state values cannot be silently used as valid sensor observations.")
    norms = np.linalg.norm(quaternion_wxyz, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("A zero-norm quaternion is invalid.")
    normalized = quaternion_wxyz / norms[:, None]
    rotations = Rotation.from_quat(normalized[:, (1, 2, 3, 0)])
    relative_rotation = (rotations[0].inv() * rotations).as_rotvec()
    result = np.column_stack((position - position[0], relative_rotation, gripper - gripper[0])).astype(np.float32)
    result[0] = 0.0
    return result


def read_trajectory(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp", *STATE_COLUMNS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing trajectory fields: {path}")
        rows = list(reader)
    if len(rows) < SAMPLE_COUNT:
        raise ValueError(f"Trajectory is too short: {path}")
    values = np.asarray([[float(row[name]) for name in ("timestamp", *STATE_COLUMNS)] for row in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite trajectory: {path}")
    timestamps = values[:, 0]
    time_differences = np.diff(timestamps)
    if np.any(time_differences < 0):
        raise ValueError(f"Trajectory timestamps run backward: {path}")
    state = relative_state(values[:, 1:4], values[:, 4:8], values[:, 8])
    indices = uniform_indices(len(rows))
    return {"state": state[indices], "timestamps": timestamps[indices], "indices": indices, "rows": len(rows), "start_time": float(timestamps[0]), "end_time": float(timestamps[-1]), "duration": float(timestamps[-1] - timestamps[0]), "repeated_timestamp_intervals": int(np.sum(time_differences == 0)), "quaternion_norm_max_deviation": float(np.max(np.abs(np.linalg.norm(values[:, 4:8], axis=1) - 1)))}


def probe_video(path: Path) -> dict:
    arguments = ["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration,start_time:frame=best_effort_timestamp_time", "-of", "json", str(path)]
    result = subprocess.run(arguments, capture_output=True, text=True, check=True, timeout=90)
    document = json.loads(result.stdout)
    if len(document.get("streams", [])) != 1:
        raise ValueError(f"Expected one selected video stream: {path}")
    stream = document["streams"][0]
    timestamps = np.asarray([float(frame["best_effort_timestamp_time"]) for frame in document["frames"]], dtype=np.float64)
    if len(timestamps) < SAMPLE_COUNT or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"Invalid decoded frame timestamps: {path}")
    declared_frames = int(stream.get("nb_frames", len(timestamps)))
    if declared_frames != len(timestamps):
        raise ValueError(f"Declared and decoded video frame counts differ: {path}")
    return {"frame_count": len(timestamps), "width": int(stream["width"]), "height": int(stream["height"]), "fps": stream["avg_frame_rate"], "duration": float(stream.get("duration", timestamps[-1] - timestamps[0])), "start_time": float(stream.get("start_time", timestamps[0])), "timestamps": timestamps}


def sample_video(path: Path, image_size: int = 224) -> dict:
    import cv2

    cv2.setNumThreads(1)
    video = probe_video(path)
    indices = uniform_indices(video["frame_count"])
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    frames = []
    try:
        for index in indices:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                raise ValueError(f"Cannot seek video frame {index}: {path}")
            valid, frame = capture.read()
            if not valid:
                raise ValueError(f"Cannot decode video frame {index}: {path}")
            if int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) != int(index) + 1:
                raise ValueError(f"Decoder did not return the requested source-frame index {index}: {path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA))
    finally:
        capture.release()
    timestamps = video.pop("timestamps")
    return {"frames": np.stack(frames), "frame_indices": indices, "sampled_timestamps": timestamps[indices], "source": video}


def prepare_demo(demo: dict, raw_root: Path, prepared_root: Path, image_size: int = 224) -> dict:
    destination = prepared_root / f"{demo['demo_id']}.npz"
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata_json"]))
            expected_shape = (SAMPLE_COUNT, 3, image_size, image_size, 3)
            if metadata["source_signature"] == demo["source_signature"] and tuple(cache["frames"].shape) == expected_shape and tuple(cache["state"].shape) == (SAMPLE_COUNT, 7):
                return {**metadata, "cache_path": display_path(destination), "cache_bytes": destination.stat().st_size, "cached": True}
    trajectory = read_trajectory(raw_root / demo["files"]["traj.csv"]["path"])
    videos = [sample_video(raw_root / demo["files"][part]["path"], image_size) for part in CAMERA_ORDER]
    frames = np.stack([video["frames"] for video in videos], axis=1)
    indices = np.stack([video["frame_indices"] for video in videos], axis=1)
    timestamps = np.stack([video["sampled_timestamps"] for video in videos], axis=1)
    metadata = {"demo_id": demo["demo_id"], "task": demo["task"], "label": demo["label"], "split": demo["split"], "repo_id": REPO_ID, "revision": REVISION, "source_signature": demo["source_signature"], "sources": demo["files"], "camera_order": list(CAMERA_ORDER), "camera_roles": ["wrist_scene_rgb", "optical_tactile_1", "optical_tactile_2"], "sample_count": SAMPLE_COUNT, "image_shape": [image_size, image_size, 3], "sampling": "Independent equally spaced ordered source-frame/row indices by normalized progress; not absolute timestamp synchronization", "state_definition": ["TCP_pos_x - initial", "TCP_pos_y - initial", "TCP_pos_z - initial", "rotvec(R_initial.inverse * R_current)_x radians", "rotvec(R_initial.inverse * R_current)_y radians", "rotvec(R_initial.inverse * R_current)_z radians", "gripper_distance - initial"], "position_gripper_units": "Unmodified native CSV units; no undocumented unit conversion", "trajectory": {key: value for key, value in trajectory.items() if key not in ("state", "timestamps", "indices")}, "videos": {part: video["source"] for part, video in zip(CAMERA_ORDER, videos)}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, frames=frames.astype(np.uint8), state=trajectory["state"].astype(np.float32), state_valid=np.isfinite(trajectory["state"]), video_frame_indices=indices, video_timestamps=timestamps, csv_row_indices=trajectory["indices"], csv_timestamps=trajectory["timestamps"], normalized_progress=np.linspace(0, 1, SAMPLE_COUNT), metadata_json=np.asarray(json.dumps(metadata)))
    temporary.replace(destination)
    return {**metadata, "cache_path": display_path(destination), "cache_bytes": destination.stat().st_size, "cached": False}


def prepare_demos(demos: list[dict], raw_root: Path, prepared_root: Path, report_path: Path, workers: int = 2, image_size: int = 224) -> list[dict]:
    reports = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_demo, demo, raw_root, prepared_root, image_size): demo["demo_id"] for demo in demos}
        for index, future in enumerate(as_completed(futures), 1):
            reports.append(future.result())
            if index % 8 == 0 or index == len(demos):
                print(f"Prepared {index}/{len(demos)} multimodal demonstrations", flush=True)
                write_json(report_path, {"repo_id": REPO_ID, "revision": REVISION, "demos": sorted(reports, key=lambda item: (TASKS.index(item["task"]), int(item["demo_id"].rsplit("_", 1)[1]))), "complete": index == len(demos)})
    return reports


def prepare_as_downloads_finish(demos: list[dict], raw_root: Path, prepared_root: Path, report_path: Path, workers: int = 2, image_size: int = 224, timeout: int = 10800) -> list[dict]:
    """Overlap extraction with downloads; downloaded files become visible atomically."""
    remaining = {demo["demo_id"]: demo for demo in demos}
    reports = []
    pending = {}
    deadline = time.monotonic() + timeout
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while remaining or pending:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for source files; {len(remaining)} demonstrations remain.")
            for name, demo in list(remaining.items()):
                if len(pending) >= workers:
                    break
                if all((raw_root / item["path"]).is_file() and (raw_root / item["path"]).stat().st_size == item["bytes"] for item in demo["files"].values()):
                    future = pool.submit(prepare_demo, demo, raw_root, prepared_root, image_size)
                    pending[future] = name
                    del remaining[name]
            if not pending:
                time.sleep(2)
                continue
            finished, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for future in finished:
                del pending[future]
                reports.append(future.result())
                if len(reports) % 8 == 0 or len(reports) == len(demos):
                    print(f"Prepared {len(reports)}/{len(demos)} multimodal demonstrations", flush=True)
                    write_json(report_path, {"repo_id": REPO_ID, "revision": REVISION, "demos": sorted(reports, key=lambda item: (TASKS.index(item["task"]), int(item["demo_id"].rsplit("_", 1)[1]))), "complete": len(reports) == len(demos)})
    return reports


def audit_prepared(manifest: dict, prepared_root: Path) -> dict:
    counts = {task: {name: 0 for name in ("train", "val", "test")} for task in TASKS}
    source_hash_splits = {}
    content_hash_owners = {}
    sessions = []
    source_summary = []
    errors = []
    for demo in manifest["demos"]:
        destination = prepared_root / f"{demo['demo_id']}.npz"
        try:
            with np.load(destination, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata_json"]))
                frames = cache["frames"]
                state = cache["state"]
                if frames.shape != (SAMPLE_COUNT, 3, 224, 224, 3) or frames.dtype != np.uint8:
                    raise ValueError("Incorrect image sample shape or dtype")
                if state.shape != (SAMPLE_COUNT, 7) or not np.isfinite(state).all():
                    raise ValueError("Invalid relative state sample")
                if not np.allclose(state[0], 0, atol=1e-7):
                    raise ValueError("Initial relative state is not zero")
                if metadata["split"] != demo["split"] or metadata["source_signature"] != demo["source_signature"]:
                    raise ValueError("Cache metadata differs from frozen split")
                counts[demo["task"]][demo["split"]] += 1
                sessions.append({"demo_id": demo["demo_id"], "task": demo["task"], "split": demo["split"], "start": float(cache["csv_timestamps"][0]), "end": float(cache["csv_timestamps"][-1])})
                source_summary.append({"demo_id": demo["demo_id"], "split": demo["split"], "trajectory": metadata["trajectory"], "videos": metadata["videos"]})
                content_signature = hashlib.sha256(frames.tobytes() + state.tobytes()).hexdigest()
                content_hash_owners.setdefault(content_signature, []).append({"demo_id": demo["demo_id"], "split": demo["split"]})
                for item in demo["files"].values():
                    source_hash_splits.setdefault(item["sha256"], set()).add(demo["split"])
        except (OSError, KeyError, ValueError) as error:
            errors.append({"demo_id": demo["demo_id"], "error": str(error)})
    all_overlapping = []
    recordings = sorted(sessions, key=lambda item: item["start"])
    for index, first in enumerate(recordings):
        for second in recordings[index + 1:]:
            if second["start"] > first["end"]:
                break
            all_overlapping.append({"first": first, "second": second})
    overlapping = [item for item in all_overlapping if item["first"]["task"] == item["second"]["task"]]
    source_leakage = [digest for digest, splits in source_hash_splits.items() if len(splits) > 1]
    repeated_content = [{"sample_content_sha256": digest, "demos": owners} for digest, owners in content_hash_owners.items() if len(owners) > 1]
    content_leakage = [group for group in repeated_content if len({item["split"] for item in group["demos"]}) > 1]
    cross_split_overlaps = [item for item in all_overlapping if item["first"]["split"] != item["second"]["split"]]
    expected = manifest["counts_per_class"]
    counts_match = all(counts[task] == expected for task in TASKS)
    summary = {"prepared_demonstrations": len(source_summary), "sampled_images": len(source_summary) * SAMPLE_COUNT * 3, "original_csv_rows": sum(item["trajectory"]["rows"] for item in source_summary), "original_video_frames_all_cameras": sum(video["frame_count"] for item in source_summary for video in item["videos"].values()), "demos_with_repeated_csv_timestamps": sum(item["trajectory"].get("repeated_timestamp_intervals", 0) > 0 for item in source_summary), "repeated_csv_timestamp_intervals": sum(item["trajectory"].get("repeated_timestamp_intervals", 0) for item in source_summary), "absolute_csv_vs_video_duration_difference_seconds": {"median": float(np.median([abs(item["trajectory"]["duration"] - item["videos"]["camera3.mp4"]["duration"]) for item in source_summary])) if source_summary else None, "max": max((abs(item["trajectory"]["duration"] - item["videos"]["camera3.mp4"]["duration"]) for item in source_summary), default=None)}}
    return {"repo_id": REPO_ID, "revision": REVISION, "passed": not errors and not source_leakage and not content_leakage and not cross_split_overlaps and counts_match, "summary": summary, "demo_counts": counts, "expected_counts_per_class": expected, "source_hash_cross_split_collisions": source_leakage, "repeated_full_sample_content": repeated_content, "sample_content_cross_split_collisions": content_leakage, "all_task_timestamp_interval_overlaps": all_overlapping, "same_task_timestamp_interval_overlaps": overlapping, "cross_split_timestamp_overlaps": cross_split_overlaps, "session_limit": "The upstream release does not provide acquisition-session identifiers. Absolute timestamp overlap is audited; arbitrary gaps are not treated as validated session boundaries. Demo-level split does not establish acquisition-session independence.", "errors": errors, "recordings": source_summary}
