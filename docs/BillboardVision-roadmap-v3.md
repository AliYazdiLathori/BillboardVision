# BillboardVision | Synthetic-first roadmap
Version 3 · 22 December 2026 · No new filming required

**First deliverable** — A pedestrian counter tested on existing morning and afternoon footage, plus a separate billboard-viewing prototype evaluated in Unity. Report both results separately.

The recordings were made near the intended upper edge of a hypothetical sign. Camera geometry is uncertain and no sign was present. A pedestrian could look toward that location for many reasons. Leave billboard attention labels unavailable throughout these recordings, including when a person looks away. A virtual overlay cannot establish what attracted someone’s attention.

## 1 · Establish a baseline with existing video | Week 1

- [ ] Inventory recording sessions, native resolution, timestamps, camera movement, zoom and known metadata. Mark unknown parameters explicitly. Keep each distinct camera setup separate.
- [ ] Select one short development clip. Draw a line across the walking path and count crossings by direction manually. Count a sustained crossing once, ignoring jitter. Define how to handle return crossings before scoring. Report passages, since the same person can return.
- [ ] Reserve independent recordings for evaluation before extracting frames. If there are only two sessions, develop on one and reserve the other. Report that time of day and session are confounded. If only one is usable, separate contiguous blocks with a gap and describe the result as within-session.
- [ ] Run the current detector and tracker. Compare manual crossings with predictions, recording misses, duplicates, absolute count error and speed. Use complete clips for tracking. Annotate boxes on a small frame sample for detection.
- [ ] Measure head width in pixels, box height, blur and occlusion across image regions. Use pixel-size bands for real footage. Leave physical distances unverified unless independently calibrated.

## 2 · Build a Unity pilot | Weeks 2–3

- [ ] Create one walkway, two rigged pedestrians and a sign with configurable width and height. Place the camera near the upper edge. Vary mounting offset, pitch, height and field of view across plausible scenarios. Document assumed values separately from measurements.
- [ ] Use two scene modes. In the first, remove the sign and compare body sizes, head widths and trajectories with development footage. In the second, enable the sign and script looks. Similar image appearance cannot establish a unique camera calibration.
- [ ] Include 20, 30, 40 and 45 m virtual trials. Pair identical walking paths with opposite head turns. Include a person looking at the camera, one looking at the sign center and one looking just beyond an edge. Test whether the rendered head crops reveal these differences.
- [ ] Export 100 pilot frames with timestamps, seed, camera parameters, sign bounds, track IDs, YOLO boxes, occlusion, head pose and gaze if available. Inspect overlays and verify ID continuity before scaling.

## 3 · Test geometric correctness | Week 4

- [ ] Map Unity coordinates to X right, Y up, Z outward with the sign at Z = 0. Keep original pixel coordinates through resizing and cropping. Store camera and sign assumptions in BILLBOARD_CONFIG and decision thresholds in ATTENTION_CONFIG.
- [ ] For head origin H and unit direction d, compute t = −Hz / dz. Handle nearly parallel rays and t ≤ 0. Check the intersection against the finite rectangle and test obstructions. Compare Python results with Unity’s independent first-hit raycast on center, corner, near-miss and occluded cases.
- [ ] Keep eye-ray hits, head-ray hits and scripted intent separate. Without eye control, evaluate head orientation only. Run once with exact simulator poses to isolate geometry errors, then with video-derived estimates to expose perception errors. Never feed simulator truth into the video model.

## 4 · Decide whether to expand synthetic training | Weeks 5–6

- [ ] Start with 500–1,000 varied frames. Prioritize observed failures such as overlapping people, small heads, motion blur and long garments. Use short sequences for motion. Hold out entire environments, avatars and trajectories for simulation tests.
- [ ] Compare the existing model with a synthetic fine-tune. If real development labels suffice, add real-only and mixed training runs. Keep the same starting weights, evaluation clips and comparable training budgets. Track annotation and rendering time.
- [ ] Select on development clips. Expand only if fewer missed passages justify the work without extra duplicates. Otherwise keep Unity for geometry tests. Freeze settings before running the reserved real session. Report regressions as well as improvements.

## 5 · Integrate and report | Weeks 7–8

- [ ] Trace one original frame through detection, tracking and shadow logging. Match recording, run, track and frame IDs. Keep uncertain signals from automatically discarding pedestrians.
- [ ] Compare heading, head pose and combined estimates on simulated sequences. Use timestamps for duration. Return toward, away or unknown. Count repeated looks separately from the number of tracks with a look.
- [ ] Report simulated missed episodes, precision, coverage and duration error by true distance and head size. Include positive episodes with no usable observations. Compare performance as camera assumptions deviate from simulator truth.
- [ ] Replay old videos with attention scoring disabled. A separate hypothetical-sign diagnostic may show how predictions change across assumed configurations. Exclude these outputs from audience totals and training labels.

| Output | Available evidence | Limit |
|---|---|---|
| Passage counts | Manually checked old videos | Applies to recorded viewpoints |
| Distance and sign intersection | Known Unity geometry | Real-world metric accuracy unverified |
| Likely viewing episodes | Held-out scripted scenes | Real audience accuracy unknown |

**Completion criterion for Stages 1–5** — Deliver a reproducible crossing-count report, a Unity test suite and a separate simulated viewing report. Leave real viewer count and viewing rate unavailable. If representative labeled footage becomes available later, evaluate it independently before claiming real viewing accuracy. No field pilot is required to complete this prototype.

## 6 · Profile and optimize the pipeline | After the first deliverable

Until this stage, collect overall processing statistics only. Use development clips for optimization and keep the reserved evaluation recordings out of tuning.

- [ ] Establish a repeatable baseline on quiet and crowded scenes. Record hardware, model versions, resolution, sampling rate and preview settings. Measure processed samples per second, video seconds covered per second of execution, latency per sample and peak GPU memory.
- [ ] Add optional component-level profiling for decoding, detection, appearance feature extraction, tracking, pose estimation, orientation analysis, visualization and CSV writing. Separate startup and warm-up from steady processing.
- [ ] Account for asynchronous CUDA execution. Use GPU events to time GPU work and a monotonic clock for CPU work and elapsed time. Measure profiling overhead by repeating the run with profiling disabled.
- [ ] Optimize the largest measured bottleneck first. Change one variable at a time and repeat the same clips. If a filtering rule skips expensive inference, record how often it fires and which observations it would exclude.
- [ ] Compare results with profiling disabled. Check frame selection, timestamps, missed and duplicate crossings, and track continuity. Evaluate any effect on viewing episodes separately in Unity.

**Completion criterion** — Document a reproducible before-and-after comparison with speed, memory use and accuracy metrics. Explain which changes were kept or rejected and why. Retain the baseline if no change offers a worthwhile improvement.

Week ranges are estimates for one developer. The footage has not been inspected for this plan.
