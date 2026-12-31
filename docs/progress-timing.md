# Progress and ETA calibration

Teffy shows phase progress and total wall time in the Preview and Pre-render panels and the Export sidebar. A future phase starts from a benchmark rate scaled to the known workload. Counted phases use completed work and recent timings to update that rate. Completed compute phases can adjust the starting estimate of future compute phases. Pre-render totals also account for measured dispatch time and the number of compressed previews likely to fit in the remaining cache.

The export status strip remains visible when you return to the settings sidebar. For video, the frame count comes from FFmpeg output, and the estimate also accounts for queued frames and closing the container.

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
$env:TEFFY_BENCH_VIDEO = (Resolve-Path target/eta-fireworks-validation.mp4).Path
cargo test --release --features gui --bin teffy-gui benchmark_progress_phases -- --ignored --nocapture
```

The benchmark prints each phase's measured duration and work count. It also prints the starting estimate and the predicted total after half the output frames. The headless benchmark measures the worker pipeline. Window drawing and playback smoothness depend on the interactive session.
