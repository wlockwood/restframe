# Progress and ETA calibration

Restframe shows phase progress and total wall time in the Preview and Pre-render panels and the Export sidebar. A future phase starts from a benchmark rate scaled to the known workload. Counted phases use completed work and recent timings to update that rate. Completed compute phases can adjust the starting estimate of future compute phases. Pre-render totals also account for measured dispatch time and the number of compressed previews likely to fit in the remaining cache.

The export status strip remains visible when you return to the settings sidebar. For video, the frame count comes from FFmpeg output, and the estimate also accounts for queued frames and closing the container.

## Progress bar

Batches, single exports, Pre-render and Preview use the same bar (`engine::timeline`). It is laid out before the work starts:

- Each video gets a width in proportion to its frames. Thick green lines separate the videos.
- Each video is divided by the share of time its phases usually take. Thin orange lines separate the phases, and are left out where they would be too close to tell apart.
- Only completed work moves the bar, so it never moves back. A phase that takes longer than usual moves it more slowly.
- In a batch, the videos still waiting are divided again after each video, by what the phases really took.
- A single job has no green lines. Phases that turn out not to be needed, such as tracking that is already cached, count as finished.
- The time left is a separate estimate. It corrects the usual times with the finished videos and the pace of the current one.

Rest the mouse on the bar, or on a phase in the list above it, to read what that phase does.

Because width follows frames, a batch bar moves more slowly through high-resolution videos.

### Benchmark

The usual times in `engine::timing` come from six videos, processed one at a time on the computer described below, with an RTX 4070 Ti for the ML runs:

| Source | Frames | Canvas |
| --- | ---: | ---: |
| 1080 × 1920 | 1072 | 1286 × 3392 |
| 1080 × 1440 | 361 | 1814 × 3432 |
| 1080 × 1920 | 412 | 1742 × 4324 |
| 1080 × 720 | 159 | 3000 × 768 |
| 368 × 656 | 1332 | 772 × 748 |
| 720 × 1280 (fireworks) | 442 | 1328 × 2098 |

ML tracking and masking to H.264, and KLT with the medoid to GIF, ran on all six. DIS with First view to H.265, SIFT with the motion mask to ProRes, and Affine LK with the medoid to PNG ran on four. Share of the total time over all six videos:

| Phase | ML to H.264 | KLT to GIF |
| --- | ---: | ---: |
| Decode source video | 5% | 2% |
| Track camera | 10% | 4% |
| Match revisits | 20% | 3% |
| Optimize camera path | 11% | 3% |
| Build panorama | 27% | 5% |
| Render and write frames | 26% | 29% |
| Finalize export | 1% | 54% |

Matching revisits depends most on the picture. It took 6 to 50 ms per frame with the ML solver. JPEG and TIFF sequences were not measured.

With the resulting estimates, the ML batch was run again. The bar never moved back in 527 samples, its largest step in half a second was 0.9%, and it stood still for at most 2 seconds. The first estimate was 256 s and the batch took 269 s. This is the same footage the estimates came from, so expect larger errors on other videos. GIF estimates are less certain: a batch of two took 52 s against a first estimate of 79 s.

These GIF figures are from before January 2027, when FFmpeg encoded GIFs on one thread after the last frame was drawn. GIF and WebP frames are now encoded side by side while the rest are drawn.

To measure other videos or settings:

```sh
cargo run --release --example batch_timing -- <output folder> ml-ba ml mp4 a.mp4 b.mp4
```

### Cost of showing the work

Pictures of the work are made only while a view asks for them. Three pairs of runs, alternating, processed the 442-frame fireworks clip with KLT and the medoid to H.264. The median time without decoding was 20.2 s with nobody watching and 19.9 s with the pictures on, so any cost is within the variation between runs. This covers making the pictures but not drawing them in the window. Set `RESTFRAME_WATCH=1` to turn them on in `batch_timing`.

## Previews and single exports

The reference run used a Ryzen 9 9950X on Windows. It pre-rendered 24 frames from a 36-frame 960 × 540 procedural clip and a 60-frame 720 × 1280 portrait excerpt of the local fireworks footage. Each solve used the entire excerpt for tracking, and the exported range contained 24 frames. The reference excerpt began at 0 seconds. A second excerpt beginning at 7 seconds was used to check the calibrated estimates.

Reference measurements included:

- Source video decode and extraction took 0.34 s for 60 frames, including startup.
- Tracking took 0.28 s for KLT, 1.99 s for DIS and 4.21 s for SIFT on the reference fireworks excerpt.
- The 24 compressed previews took 0.04 s to resize and encode on that excerpt. The synthetic clip took approximately 0.06–0.07 s.
- PNG-sequence and H.264 export took 1.21 s and 1.34 s on the reference excerpt. H.264 finalization took 0.11 s.

On the second excerpt, the total predicted after 12 of 24 previews was within 6% of the measured total for all four solvers.

| Solver | Starting estimate | Estimated total halfway through | Measured total |
| --- | ---: | ---: | ---: |
| Affine LK | 1.19 s | 1.74 s | 1.65 s |
| KLT rotation BA | 0.84 s | 1.74 s | 1.73 s |
| DIS keyframe BA | 3.17 s | 4.71 s | 4.70 s |
| SIFT rotation BA | 2.70 s | 3.60 s | 3.59 s |

The measurements are starting estimates. Canvas coverage, exposure changes, storage speed, an encoder's buffering, and different machines affect actual rates. The optional ML solver and other export formats use provisional seeds. Uncounted work can report that it is still estimating once the initial prediction expires.

## Reproduce

Use a short clip you have locally. The example uses the fireworks test footage. Omitting the environment variable runs the procedural cases only.

```powershell
New-Item -ItemType Directory -Force target | Out-Null
ffmpeg -v error -y -ss 7 -i PXL_20260705_051300432.mp4 -t 2 -map 0:v:0 -an -c:v libx264 -preset ultrafast target/eta-fireworks-validation.mp4
$env:RESTFRAME_BENCH_VIDEO = (Resolve-Path target/eta-fireworks-validation.mp4).Path
cargo test --release --features gui --bin restframe-gui benchmark_progress_phases -- --ignored --nocapture
```

The benchmark prints each phase's measured duration and work count. It also prints the starting estimate and the predicted total after half the output frames. The headless benchmark measures the worker pipeline. Window drawing and playback smoothness depend on the interactive session.
