"""Isolated Vidu-S3 Mini real-time serving benchmark. Single-stream comparison with sampled HBM."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import json
import os
import shutil
import threading
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = os.environ["MODEL"]
MEDIA = os.environ["MEDIA"]
SIZES = {"384": (576, 1024), "512": (768, 1376)}


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def log(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


def payload(preset, frames):
    w, h = SIZES[preset]
    return dict(
        type="session.start",
        model="vidu-s3",
        prompt="The person looks toward the camera and speaks naturally with small head movements.",
        width=w,
        height=h,
        fps=24,
        num_frames=frames,
        guidance_scale=1.0,
        seed=42,
        extra_params=dict(
            image_path=MEDIA + "/avatar_example_image.png",
            audio_path=MEDIA + "/avatar_example_audio.wav",
            backbone_resolution=preset,
        ),
    )


def deployment(count):
    filename = "mini-template.yaml"
    template = (
        (HERE / filename)
        .read_text()
        .replace("vae_patch_parallel_size: 1", "vae_patch_parallel_size: " + str(count))
    )
    logical = ",".join(map(str, range(count)))
    return (
        template.replace('devices: "0"', f'devices: "{logical}"')
        .replace("sequence_parallel_size: 1", f"sequence_parallel_size: {count}")
        .replace("ulysses_degree: 1", f"ulysses_degree: {count}")
    )


def environment(args, src):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(
            ("VLLM_OMNI_VIDU_", "VIDU_", "VLLM_TORCH_PROFILER_", "VLLM_PROFILER_")
        ):
            env.pop(key)
    paths = [str(src)]
    env.update(
        ASCEND_RT_VISIBLE_DEVICES=args.cards,
        VLLM_NO_USAGE_STATS="1",
        OMP_NUM_THREADS="8",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
        HCCL_ALGO="allgather:mesh;reducescatter:mesh",
    )
    for path in env.get("PYTHONPATH", "").split(os.pathsep):
        if (
            path
            and not (Path(path) / "sitecustomize.py").exists()
            and path not in paths
        ):
            paths.append(path)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def idle(cards, out):
    for attempt in range(12):
        state = subprocess.check_output(["npu-smi", "info"], text=True)
        (out / "before.txt").write_text(state)
        if all(f"No running processes found in NPU {i} " in state for i in cards):
            return
        time.sleep(3)
    raise RuntimeError(f"NPU(s) occupied in {cards}. No server started")


async def keepalive(ws):
    while True:
        await asyncio.sleep(10)
        await ws.send('{"type":"session.ping"}')


def metrics(msg, media, done):
    expected = [13] + [12] * ((msg["num_frames"] - 13) // 12)
    if [d["frames"] for d in media] != expected:
        raise ValueError(f"Unexpected media frame counts {media}")
    if any(d["index"] is not None and d["index"] != i for i, d in enumerate(media)):
        raise ValueError(f"Non-sequential media chunks {media}")
    first, last = media[0]["time_s"], media[-1]["time_s"]
    n = sum(expected)
    return dict(
        frames=n,
        blocks=len(media),
        first_frames=expected[0],
        first_s=first,
        last_media_s=last,
        e2e_s=done,
        fps=n / last,
        after_first_fps=(n - expected[0]) / (last - first),
    )


async def request(port, msg, out, name):
    from websockets.asyncio.client import connect

    events, media, parts = [], [], []
    pending = None
    data = json.dumps(msg)
    async with connect(
        f"ws://127.0.0.1:{port}/v1/realtime/video",
        compression=None,
        max_size=None,
        ping_interval=None,
        proxy=None,
    ) as ws:
        start = time.monotonic()
        await ws.send(data)
        task = asyncio.create_task(keepalive(ws))
        try:
            async with asyncio.timeout(2400):
                while True:
                    item = await asyncio.wait_for(ws.recv(), 900)
                    elapsed = time.monotonic() - start
                    if isinstance(item, bytes):
                        if pending is None or pending["byte_length"] != len(item):
                            raise ValueError("Binary payload and metadata do not agree")
                        parts.append(item)
                        event = dict(
                            type="binary",
                            kind=pending["kind"],
                            time_s=elapsed,
                            bytes=len(item),
                            frames=int(pending.get("num_frames") or 0),
                            index=pending.get("generation_chunk_index"),
                        )
                        events.append(event)
                        if event["kind"] == "media":
                            media.append(event)
                            log(name, "block", len(media), "arrival", round(elapsed, 6))
                        pending = None
                        continue
                    event = json.loads(item)
                    kind = event["type"]
                    events.append({**event, "time_s": elapsed})
                    if kind.endswith("error"):
                        raise RuntimeError(event)
                    if kind == "video.chunk_metadata":
                        if pending is not None:
                            raise ValueError("Missing binary chunk")
                        pending = event
                    if kind == "session.done":
                        if event.get("stopped") or pending is not None:
                            raise RuntimeError("Incomplete video")
                        break
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            save(out / f"{name}_events.json", events)
    result = dict(start_monotonic_s=start, **metrics(msg, media, elapsed))
    video = b"".join(parts)
    path = out / f"{name}.mp4"
    path.write_bytes(video)
    result.update(sha256=hashlib.sha256(video).hexdigest(), bytes=len(video))
    if shutil.which("ffprobe"):
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-show_entries",
                    "stream=codec_type,codec_name,nb_read_frames,width,height,sample_rate,r_frame_rate",
                    "-of",
                    "json",
                    str(path),
                ],
                text=True,
            )
        )
        save(out / f"{name}_ffprobe.json", info)
        (v,) = [s for s in info["streams"] if s["codec_type"] == "video"]
        (a,) = [s for s in info["streams"] if s["codec_type"] == "audio"]
        if (
            v["width"],
            v["height"],
            int(v["nb_read_frames"]),
            int(a["sample_rate"]),
        ) != (msg["width"], msg["height"], msg["num_frames"], 48000):
            raise ValueError(info)
    return result


def ready(server, port):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(900):
        if server.poll() is not None:
            raise RuntimeError(f"Worker exited {server.returncode}")
        try:
            with http.open(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("Server health timeout")


def stop(server):
    if server.poll() is None:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=90)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=45)
    log("Stopped temporary server", server.pid)


def sample(cards, out, stop_event):
    with (out / "hbm.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["monotonic_s"] + [f"npu{i}_MB" for i in cards])
        while not stop_event.is_set():
            now = time.monotonic()
            state = subprocess.check_output(["npu-smi", "info"], text=True)
            usage = {
                int(i): int(m)
                for i, m in re.findall(
                    r"\|\s*(\d+)\s*\|\s*Ascend950DT[^\n]*\n[^\n]*?([0-9]+)\s*/\s*98304",
                    state,
                )
            }
            if all(i in usage for i in cards):
                writer.writerow(
                    [(now + time.monotonic()) / 2] + [usage[i] for i in cards]
                )
                f.flush()
            stop_event.wait(0.2)


def run(args):
    cards = [int(i) for i in args.cards.split(",")]
    if (
        len(set(cards)) != len(cards)
        or len(cards) not in (1, 4)
        or not all(0 <= i <= 7 for i in cards)
    ):
        raise ValueError("Specify one or four distinct device IDs")
    if args.frames < 97 or (args.frames - 13) % 12 or args.repeats < 1:
        raise ValueError(
            "Expected at least 97 frames (12n+1), and at least one measurement"
        )
    if len(args.preset) != len(set(args.preset)):
        raise ValueError("Duplicate preset")
    out = args.out.resolve()
    src = args.src.resolve()
    if not (src / "vllm_omni/__init__.py").is_file():
        raise FileNotFoundError(src)
    if (src / ".git").exists():
        sha = subprocess.check_output(
            ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
        ).strip()
        subprocess.run(
            ["git", "-C", str(src), "diff", "--quiet", "HEAD", "--", "vllm_omni"],
            check=True,
        )
    else:
        sha = (
            (src / "HEAD.sha").read_text().strip()
            if (src / "HEAD.sha").is_file()
            else "archive"
        )
    env = environment(args, src)
    for need in (
        MODEL,
        MEDIA + "/avatar_example_image.png",
        MEDIA + "/avatar_example_audio.wav",
    ):
        if not Path(need).exists():
            raise FileNotFoundError(need)
    if not shutil.which("vllm") or not shutil.which("npu-smi"):
        raise RuntimeError("vllm and npu-smi must be available")
    out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        port = sock.getsockname()[1]
    config = out / "mini.yaml"
    config.write_text(deployment(len(cards)))
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--omni",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "vidu-s3",
        "--deploy-config",
        str(config),
        "--allowed-local-media-path",
        MEDIA,
    ]
    save(
        out / "server.json",
        dict(
            omni=sha,
            source=str(src),
            command=cmd,
            mode="mx",
            variant="mini",
            phase="clean",
            frames=args.frames,
            vae_degree=len(cards),
            repeats=args.repeats,
            env={
                k: env[k]
                for k in ("ASCEND_RT_VISIBLE_DEVICES", "HCCL_ALGO", "OMP_NUM_THREADS")
            },
        ),
    )
    idle(cards, out)
    rows = []
    with (out / "server.log").open("w") as log_file:
        server = subprocess.Popen(
            cmd,
            cwd=src,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (out / "server.pid").write_text(str(server.pid))
        log("Starting", out, sha, server.pid, port)
        try:
            ready(server, port)
            finish = threading.Event()
            monitor = threading.Thread(
                target=sample, args=(cards, out, finish), daemon=True
            )
            monitor.start()
            for preset in args.preset:
                subdir = out / preset
                subdir.mkdir()
                msg = payload(preset, args.frames)
                save(subdir / "request.json", msg)
                measured = []
                for name in ["warmup"] + [f"timed{i + 1}" for i in range(args.repeats)]:
                    log("START", preset, name)
                    result = asyncio.run(request(port, msg, subdir, name))
                    row = dict(
                        mode="mx",
                        devices=args.cards,
                        npu_count=len(cards),
                        preset=preset,
                        resolution=f"{msg['width']}x{msg['height']}",
                        case=name,
                        **result,
                    )
                    log("DONE", json.dumps(row))
                    rows.append(row)
                    save(out / "metrics.json", rows)
                    with (out / "metrics.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerows(rows)
                    if name != "warmup":
                        measured.append(row)
                summary = {
                    k: statistics.median(r[k] for r in measured)
                    for k in (
                        "first_s",
                        "last_media_s",
                        "e2e_s",
                        "fps",
                        "after_first_fps",
                    )
                }
                summary["identical_mp4_including_warmup"] = (
                    len({r["sha256"] for r in rows if r["preset"] == preset}) == 1
                )
                log("MEDIAN", preset, json.dumps(summary))
                save(subdir / "median.json", summary)
            finish.set()
            monitor.join()
            (out / "clean.complete").touch()
        finally:
            stop(server)
    (out / "complete").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cards", required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--preset", nargs="+", choices=sorted(SIZES), default=["384", "512"])
    p.add_argument("--frames", type=int, default=241)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--src", type=Path, default=ROOT / "omni")
    a = p.parse_args()
    try:
        run(a)
    except Exception:
        if (a.out / "server.log").is_file():
            print(
                "\n".join(
                    (a.out / "server.log")
                    .read_text(errors="replace")
                    .splitlines()[-42:]
                ),
                file=sys.stderr,
            )
        raise
