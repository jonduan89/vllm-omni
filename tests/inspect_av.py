"""Decode every MP4, validate both tracks, compare timings and bytes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def inspect(path):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_frames",
            "-show_streams",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,r_frame_rate,channels:"
            "frame=media_type,best_effort_timestamp_time,nb_samples",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(probe)
    streams = {stream["codec_type"]: stream for stream in data["streams"]}
    v, a = streams["video"], streams["audio"]
    assert (v["codec_name"], v["width"], v["height"], v["r_frame_rate"]) == (
        "h264",
        768,
        1376,
        "24/1",
    )
    assert a["codec_name"] == "aac" and int(a["sample_rate"]) == 48000
    tracks = {}
    for kind in ("video", "audio"):
        frames = [f for f in data["frames"] if f["media_type"] == kind]
        starts = [float(f["best_effort_timestamp_time"]) for f in frames]
        ends = [
            t + (int(f["nb_samples"]) / 48000 if kind == "audio" else 1 / 24)
            for t, f in zip(starts, frames)
        ]
        gaps = [x - y for x, y in zip(starts[1:], ends[:-1])]
        tracks[kind] = dict(
            frames=len(frames),
            start_s=starts[0],
            end_s=ends[-1],
            duration_s=ends[-1] - starts[0],
            max_abs_gap_s=max(map(abs, gaps)),
        )
    assert tracks["video"]["frames"] == 241
    alignment = {
        k: tracks["audio"][k] - tracks["video"][k] for k in ("start_s", "end_s")
    }
    return dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        streams=streams,
        decoded=tracks,
        audio_minus_video_s=alignment,
    )


def main():
    for folder in sys.argv[1:]:
        root = Path(folder)
        metrics = json.loads((root / "metrics.json").read_text())
        results = {}
        for row in metrics:
            path = root / "512" / (row["case"] + ".mp4")
            result = inspect(path)
            assert result["sha256"] == row["sha256"] and result["bytes"] == row["bytes"]
            results[row["case"]] = result
        (root / "av.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            root,
            len(results),
            "decoded,",
            len({r["sha256"] for r in results.values()}),
            "distinct",
        )
        print(results["timed1"]["decoded"], results["timed1"]["audio_minus_video_s"])


if __name__ == "__main__":
    main()
