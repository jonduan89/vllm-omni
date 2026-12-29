# Vidu S3 Avatar Mini on four Ascend 950DTs

[PR #13083](https://github.com/vllm-project/vllm-omni/pull/13083) prepares retained history once per chunk. In this single-stream test the median time to `session.done` fell by **380 ms (3.24%)**. Delivery after the first block rose from **21.53 to 22.36 FPS**. This is below the 24 FPS target.

| Generated output and measurements | Revision | MP4 | Per-request data | Events from the first timed request |
|---|---|---|---|---|
| Parent | [4b5fb0bb](https://github.com/vllm-project/vllm-omni/commit/4b5fb0bb0e9be0a05914e564c2fdfc648c3f13ea) | [Base video with audio](base/512/timed1.mp4) | [Metrics](base/metrics.json) | [Trace](base/512/timed1_events.json) |
| PR | [2f506de6](https://github.com/vllm-project/vllm-omni/commit/2f506de673248a41ba628755fbcdfc7b14f05ae2) | [PR video with audio](head/512/timed1.mp4) | [Metrics](head/metrics.json) | [Trace](head/512/timed1_events.json) |

## Measured results

Each column contains five timed requests after a separate warm-up. P100 is the highest observation. [Machine-readable results](summary.json) also include the minimum. Latency rows measure session time from immediately before the client sends `session.start`.

| Metric | Base P50 | Base P100 | PR P50 | PR P100 |
|---|---:|---:|---:|---:|
| First binary media block, 13 frames (s) | 1.124 | 1.145 | 1.108 | 1.147 |
| First to last binary media block, 228 frames (s) | 10.592 | 10.712 | 10.199 | 10.260 |
| Last media to session.done (ms) | 2.92 | 5.08 | 2.99 | 4.48 |
| End to end, through session.done (s) | 11.719 | 11.839 | 11.339 | 11.372 |
| Stage 0 reported by server (s) | 11.67 | 11.78 | 11.29 | 11.32 |
| Total FPS, 241 / last media time | 20.57 | 20.63 | 21.26 | 21.33 |
| FPS after first, 228 / (last − first) | 21.53 | 21.64 | 22.36 | 22.37 |

The main change was in delivery of the remaining 19 blocks. Independent medians need not sum to the median total. The first-block ranges overlap. The 0.07 ms increase in median finalization time falls inside the observed variation. Across 95 inter-block intervals per revision, the median gap was 565 → 544 ms. The slowest gap was 732 ms before block 6 in base request 1 and 729 ms before block 13 in PR request 4. This is a timing observation. The client trace cannot identify individual kernel costs.

| Sampled maximum HBM during requests 4 and 5 (MB) | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
|---|---:|---:|---:|---:|
| [Parent samples](base/hbm.csv) | 56,400 | 38,040 | 38,041 | 38,025 |
| [PR samples](head/hbm.csv) | 58,810 | 40,452 | 40,452 | 40,437 |

The working buffers trade approximately 2,410–2,412 MB of additional observed HBM per rank for less repeated work. The server reported the same paged cache geometry on both sides, with 209 blocks, 24 layers, eight local KV heads, head dimension 128 and session capacity one.

## Output checks

The server delivered 20 media blocks per request and a terminal `session.done`. The two generated MP4s matched byte for byte. All 12 files including warm-ups had SHA-256 `18d0483fc80daffe4fcceb72f944a1f98698987117aa0f536598a2568ac7668d`.

[Base decoding](base/av.json) and [PR decoding](head/av.json) both found 241 H.264 frames at 768 × 1376, 24 fps (10.0417 s) and 48 kHz AAC. Each block reported exactly 2,000 audio samples per video frame. Decoded audio started 21.33 ms before and ended 27.67 ms after video on both sides, within one video frame (41.67 ms). Neither track had timestamp gaps exceeding 0.001 ms. The media are model-generated comparison samples.

## Reproduce the comparison

Use the [Ascend setup](https://github.com/vllm-project/vllm-omni/blob/2f506de673248a41ba628755fbcdfc7b14f05ae2/recipes/GensPI/Vidu-S3-NPU-950DT.md) with an installed vLLM-Omni CLI. The runner puts each checkout first on `PYTHONPATH`. The checks compared the parent commit with its immediate child. Both used the same model files. No third-party Eagle operators or feature branch changes were added.

* Four Ascend 950DTs with 96 GiB each, CANN 9.3.0.P253, npu-smi 25.6.rc3.1. Python 3.12.13, vLLM 0.35.0+empty, vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c, torch 2.13.0+cpu with torch_npu 2.13.0.post1, MindIE-SD 3.3.4, websockets 17.4 and FFmpeg 4.4.2.
* [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3) Avatar Mini. The BF16 backbone and INT8 Avatar refiner are both converted at load time to MXFP8. See [model metadata checksums](model-metadata.sha256) to identify the local export. The snapshot has no recorded repository revision.
* The [demo assets](https://github.com/shengshu-ai/Vidu-S3/tree/667b55a0358e19827cb6858dcbdc2ddb3d25f6c7/assets) match upstream Git blobs `77b7c4873eac5255aeebf112c80efda15760cac9` for the image and `85682429507345cb4fc1d7174d66657a914748ad` for the audio. The [session request](base/512/request.json) includes the prompt, preset 512, seed 42 and guidance scale 1.
* A single eager AR-Diffusion stage uses SP/Ulysses 4, VAE patch parallelism 4, TP 1, ring 1 and one live sequence. The [deployment](base/mini.yaml) sets one streaming engine step. Internally the [Avatar backbone](https://github.com/vllm-project/vllm-omni/blob/2f506de673248a41ba628755fbcdfc7b14f05ae2/vllm_omni/diffusion/models/vidu_s3/dense_backbone.py#L114-L116) uses three Euler intervals with an extra clean write for sink history. Both runs used the same schedule. Diffusion and device profilers were off.
* The test environment had preinstalled package metadata for a different Omni build. Both launches warned about version metadata and an unrelated optional Kimi Audio renderer. The loaded Omni source paths, deployment, model and completion traces were checked for both revisions.

Run from this evidence checkout. Point `MODEL` at the assembled model directory and `MEDIA` at a directory containing the two example files. Use idle devices. The runner launches a temporary loopback server and stops it after its sessions.

```bash
export MODEL=/models/Vidu-S3 MEDIA=/media
git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm-omni.git source
git -C source fetch origin refs/pull/13083/head
git -C source worktree add --detach ../src-base 4b5fb0bb0e9be0a05914e564c2fdfc648c3f13ea
git -C source worktree add --detach ../src-head 2f506de673248a41ba628755fbcdfc7b14f05ae2
for rev in base head; do
  python3 tests/bench.py "run-$rev" --src "src-$rev" --cards 0,1,2,3 --frames 241 --preset 512 --repeats 5
  sleep 60
done
python3 tests/inspect_av.py run-base run-head
cmp run-base/512/timed1.mp4 run-head/512/timed1.mp4
```

## Check the published files

```bash
python3 tests/summarize.py
cmp base/512/timed1.mp4 head/512/timed1.mp4
sha256sum -c SHA256SUMS
```

Each revision includes one MP4 from timed request 1. The other five files on each side had the same bytes. The server decoded all runs with ffprobe and recorded frame timing in `av.json`. The track start and end comparisons measure timestamp alignment. They cannot assess perceptual lip sync.

* `metrics.json` contains per-request measurements. Session times are relative to that revision's warm-up start. The `512/*_events.json` traces contain the actual WebSocket metadata, binary sizes, times and terminal events. Local paths and request IDs were replaced. No binary payload was re-encoded.
* `stage.csv` contains the three timing fields from each server OmniTiming record in request order, rounded by the server to 0.01 s. Stage 0 is the only stage. The server did not expose separate denoising, encoding, postprocessing or transport timings. Stage timing overlaps client streaming.
* `hbm.csv` contains device-wide samples in the final two measured sessions on both sides. The original in-process sampler missed the separator in this npu-smi format. An external sampler captured those sessions. The replay script includes the corrected parser. Timestamps use the midpoint of each query. These sampled maxima can miss transient peaks and include memory outside the allocator.
* The benchmark ran base first and head second. The first session after each launch was a warm-up. Results describe a single stream on this host. There is no concurrency scaling or Pro hardware claim.

OpenAI Codex assisted with the benchmark scripts, data checks and report. The MP4s are Vidu S3 model outputs.
