# Restframe tracker comparison

For long jumps, try two 15-frame DIS registrations with robust homography fitting and affine fallback. Keep the short-link tracker available. This is an experimental comparison, isolated from the GUI, CLI and OFX defaults.

## Results

The input was PXL_20260705_051300432.mp4, SHA-256 346DA1612DF1BF33D563E790868109D902AEF913C3637311E176DAA23026E206. OpenCV decoded 442 frames in portrait orientation. Each tracker received the same 270 by 480 grayscale images. Fourteen evenly spaced 31-frame windows covered the clip.

The real score is normalized correlation of high-pass log luma over the warped overlap. Higher is better. It measures agreement of image detail, including moving fireworks. It cannot establish camera ground truth. Blank CSV entries indicate no usable estimate or score, including overlap below 60%. Timing is median wall time per requested endpoint, including failed attempts, excluding decoding and scoring. Compositions include the cost of all their links from scratch. A production cache could change the speed ranking. Rust timings include pipe transfer, grayscale to RGBA conversion and pyramid construction.

| 30-frame estimate | Scored / 14 | Median | 10th percentile | ms |
|---|---:|---:|---:|---:|
| Raw LK | 13 | .524 | .010 | 22 |
| Local contrast LK | 14 | .474 | .005 | 34 |
| Gain/bias LK | 14 | .471 | .009 | 31 |
| Gain/bias LK chained | 13 | .369 | .008 | 491 |
| ORB affine | 6 | .602 | .593 | 6 |
| ORB affine then LK | 6 | .607 | .592 | 19 |
| ORB homography | 6 | .600 | .591 | 6 |
| SIFT homography | 0 | - | - | 21 |
| SIFT rotation | 10 | .549 | .275 | 21 |
| DIS affine | 11 | .586 | .317 | 19 |
| DIS homography | 11 | .587 | .351 | 18 |
| DIS then LK | 11 | .591 | .369 | 45 |
| Cycle-gated LK with DIS fallback | 11 | .590 | .351 | 73 |
| DIS chained | 12 | .337 | .014 | 551 |
| DIS two 15-frame jumps | 12 | .511 | .343 | 36 |
| Joint DIS path | 13 | .502 | .260 | 819 |
| Recursive DIS with bounded LK | 13 | .537 | .240 | 49 |
| Cross-checked paths | 9 | .592 | .421 | 149 |

Scores summarize accepted windows only. Compare matched windows before drawing conclusions. Against chained gain/bias LK, two DIS jumps won 8 of 11 shared windows with median paired change +.072. Direct DIS then LK won 9 of 10 (+.053). Joint fitting won 9 of 12 (+.017). Chaining DIS won only 2 of 12 (-.136). Adjacent frames were close, with median .745 for both gain/bias and DIS. Thresholds intentionally reject spatially concentrated matches. The SIFT result describes this implementation and its support checks.

## Known geometry

Median worst-corner error in tracking pixels, six seeded textures per cell. Camera rotations include small tilt and roll components. The second view comes from the same oversized texture without black wedges. Exposure, a moving rectangular patch and incorrect focal length are separate 2-degree stress cases.

| Method | 0.5 deg | 2 deg | 5 deg | Exposure | Moving patch | Focal mismatch |
|---|---:|---:|---:|---:|---:|---:|
| Gain/bias LK | 1.056 | 4.890 | 31.375 | 5.016 | 4.554 | 7.320 |
| ORB affine then LK | 1.056 | 4.890 | 14.029 | 5.016 | 4.554 | 7.320 |
| ORB homography | 1.348 | 1.301 | 1.812 | 1.105 | .351 | .895 |
| SIFT homography | .016 | .030 | .055 | .037 | .033 | .030 |
| SIFT rotation | .009 | .013 | .014 | .010 | .012 | 3.326 |
| DIS affine | 1.058 | 5.371 | 18.616 | 4.942 | 4.521 | 7.629 |
| DIS homography | .037 | .042 | .101 | .190 | .078 | .046 |
| DIS then LK | .032 | .028 | .125 | .074 | .056 | .038 |

Rotation assumes a centered camera with focal length equal to image width. The mismatch test uses 70% of that length. DIS uses medium forward/backward flow with textured samples and robust fitting. The projective fit falls back to affine if validation fails. LK refinement composes affine updates onto its seed. The adaptive variant accepts LK if its reverse cycle closes within .75 pixels at every corner. This check missed affine model error at 2 degrees.

For six independent 31-frame 5-degree pans, median endpoint errors were 12.649 pixels for chained LK, 2.348 for chained DIS, .118 for two DIS jumps and .216 for joint fitting. Joint fitting reconciles estimated transforms within each window using robust reprojection at nine points per link. It does not perform whole-clip bundle adjustment. Recursive DIS splits rejected jumps and bounds LK corrections to 2 pixels. It scored .126 median but missed one pan by 70.525 pixels. It also scored only .001 on the real window starting at 316.

After observing that failure, checked.py required agreement within 3 pixels between two paths using steps of 30, 15, 10 or 5. It corrected the missed pan, at the cost of coverage. Twelve additional synthetic seeds gave median errors .158 for cross-checking and .119 for two jumps. Across all 18 synthetic pans, two jumps had median .119 and maximum .152. These are similar textures with pure rotations. Further validation needs daylight, parallax, rolling shutter and rendered border inspection.

## Reproduce from the repository root in PowerShell

Use Python 3.10 and a release build. The script runs OpenCV and Rayon with one worker each. The reference run used the local working tree and did not change application source. The native example uses the actual motion solver with the pipeline's 35% link threshold. This does not exercise Auto selection, panorama weights, production decoding or rendering.

~~~powershell
cargo build --release --example tracker_pipe
python -m venv target/tracker-venv
$py = "target/tracker-venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = "1"
& $py -m pip install -r tools/tracker_lab/requirements.txt
& $py -B tools/tracker_lab/test_trackers.py
& $py -B tools/tracker_lab/compare.py PXL_20260705_051300432.mp4
& $py -B tools/tracker_lab/check_path.py
& $py -B tools/tracker_lab/checked.py PXL_20260705_051300432.mp4
& $py -B tools/tracker_lab/summary.py target/tracking.csv
& $py -B tools/tracker_lab/summary.py target/path-check.csv
& $py -B tools/tracker_lab/summary.py target/checked.csv
~~~

The original rows are in comparison.csv, path-check.csv and checked.csv beside this file. The video is local and excluded from version control. For long clips, trim to a representative excerpt first. The harness holds the downscaled frames in memory.

## Native Panogif camera paths

The release benchmark uses the same 14 windows and overlap score as the
experimental runs above. Each window starts a fresh native solver with all 31
tracking images. Its final frame is scored against its first. Runtime covers
matching, robust fitting and bundle adjustment in Rust. It excludes decoding,
data transfer, correlation and compositing. The reported RMS measures the
endpoint's accepted feature reprojections in tracking pixels.

| Native solver | Scored / 14 | Median correlation | 10th percentile | Median solve ms | Median endpoint RMS (px) |
|---|---:|---:|---:|---:|---:|
| KLT + BA | 14 | .486 | .087 | 316 | .598 |
| DIS keyframes + BA | 14 | .483 | .100 | 2,365 | .553 |
| RootSIFT + BA | 12 | .563 | .293 | 1,679 | .847 |

The scored and accepted window counts coincide for this run. RootSIFT did
not connect the endpoint in windows starting at frames 221 and 284. KLT and
DIS accepted endpoints in windows 284 and 316, where their correlation was
near zero. RootSIFT also scored near zero in window 316. On shared windows
with the earlier chained gain/bias LK, KLT won 10 of 13 (median paired change
+.024), DIS won 12 of 13 (+.031), and RootSIFT won 10 of 12 (+.037).

[Raw results](native-paths.csv) include the model choice and diagnostic
point counts. Median endpoint inlier fractions were 99.0% for KLT, 98.9%
for DIS, and 92.5% for RootSIFT. These fractions count geometrically
accepted points and can be high in low-correlation windows. DIS used
the homography model in window 284. The other accepted windows used
rotations. The clip covers exposure changes and moving fireworks, so these
measurements cannot establish camera ground truth or performance on other scenes.

```powershell
cargo build --release --features cli --example tracker_path_pipe
$env:OPENBLAS_NUM_THREADS = "1"
$env:RAYON_NUM_THREADS = "1"
& target/tracker-venv/Scripts/python.exe -B tools/tracker_lab/native_paths.py PXL_20260705_051300432.mp4
```

## Sapling lap regression

The optional [integration test](../../tests/saplings.rs) uses the original 861-frame clip locally. Provide FFmpeg on PATH. In PowerShell run

```powershell
$env:RESTFRAME_SAPLINGS = "$HOME\Downloads\PXL_20260330_230853927.mp4"
cargo test --release --test saplings -- --ignored --nocapture
```

Leave `RESTFRAME_TEST_MODELS` unset for the non-ML path. To repeat with LightGlue, set it to the model directory and verify the runtime messages. Set `RESTFRAME_TEST_PREVIEWS` to an output folder for grayscale renders of both passes in Auto and mirrored two-row layouts. Set `RESTFRAME_SOLVER_STATS=1` for diagnostic output.

The test checks all poses, the worst single-frame rotation, the house return, a trunk visible on both passes, the total sweep and background agreement. The angular tolerances allow for camera translation and approximate landmark positions. Run the library tests as well for ordinary pans, genuine zooms, moving foreground and synthetic full circles.
