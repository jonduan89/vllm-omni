"""Recalculate the published single-session metrics and check all traces."""

import csv
import hashlib
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def summarize(label):
    root = Path(label)
    rows = read(root / "metrics.json")
    stages = list(csv.DictReader((root / "stage.csv").read_text().splitlines()))
    av = read(root / "av.json")
    output = root / "512/timed1.mp4"
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert len(rows) == len(stages) == 6
    samples = list(csv.DictReader((root / "hbm.csv").read_text().splitlines()))
    peak, per_session, times = [], [], []
    for row, stage in zip(rows, stages):
        name = row["case"]
        assert name == stage["case"]
        trace = read(root / "512" / (name + "_events.json"))
        assert trace[-1]["type"] == "session.done" and not trace[-1]["stopped"]
        frames = [e for e in trace if e["type"] == "binary" and e["kind"] == "media"]
        metadata = [
            e
            for e in trace
            if e["type"] == "video.chunk_metadata" and e["kind"] == "media"
        ]
        assert [f["frames"] for f in frames] == [13] + [12] * 19
        assert [f["index"] for f in frames] == list(range(20))
        assert len(metadata) == 20
        assert all(
            e["num_audio_samples"] * 24 == e["num_frames"] * e["audio_sample_rate"]
            for e in metadata
        )
        assert sum(e["bytes"] for e in trace if e["type"] == "binary") == row["bytes"]
        assert row["sha256"] == av[name]["sha256"] == digest
        assert row["bytes"] == output.stat().st_size
        assert av[name]["decoded"]["video"]["frames"] == 241
        assert all(
            abs(offset) < 1 / 24 for offset in av[name]["audio_minus_video_s"].values()
        )
        assert all(
            track["max_abs_gap_s"] < 0.00001 for track in av[name]["decoded"].values()
        )
        first = frames[0]["time_s"]
        last = frames[-1]["time_s"]
        done = trace[-1]["time_s"]
        assert (
            first == row["first_s"]
            and last == row["last_media_s"]
            and done == row["e2e_s"]
        )
        assert (
            row["after_first_fps"] == 228 / (last - first) and row["fps"] == 241 / last
        )
        if name == "warmup":
            continue
        for prev, curr in zip(frames, frames[1:]):
            times.append((curr["time_s"] - prev["time_s"], name, curr["index"] + 1))
        per_session.append(
            dict(
                first_s=first,
                tail_s=last - first,
                finalization_ms=(done - last) * 1000,
                e2e_s=done,
                stage_0_s=float(stage["stage_0_s"]),
                total_fps=241 / last,
                sustained_fps=228 / (last - first),
            )
        )
        if name in ("timed4", "timed5"):
            start = row["start_monotonic_s"]
            within = [
                m for m in samples if start <= float(m["monotonic_s"]) <= start + done
            ]
            assert within
            peak.append(
                dict(
                    case=name,
                    samples=len(within),
                    rank_peak_MB=[
                        max(int(m[f"npu{i}_MB"]) for m in within) for i in range(4)
                    ],
                )
            )
    results = {}
    for key in per_session[0]:
        vals = [item[key] for item in per_session]
        results[key] = dict(min=min(vals), p50=statistics.median(vals), p100=max(vals))
    return dict(
        revision=read(root / "revision.json")["omni"],
        media_sha256=digest,
        metrics=results,
        memory=peak,
        tick_p50_s=statistics.median(t[0] for t in times),
        slowest_tick_s_case_block=max(times),
    )


def main():
    assert read(Path("base/512/request.json")) == read(Path("head/512/request.json"))
    assert Path("base/mini.yaml").read_bytes() == Path("head/mini.yaml").read_bytes()
    data = {rev: summarize(rev) for rev in ("base", "head")}
    data["identical_mp4"] = (
        Path("base/512/timed1.mp4").read_bytes()
        == Path("head/512/timed1.mp4").read_bytes()
    )
    data["p50_change_percent"] = {
        key: 100 * (data["head"]["metrics"][key]["p50"] / value["p50"] - 1)
        for key, value in data["base"]["metrics"].items()
    }
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
