# BillboardVision | Test the viewing assumptions in Unity
Version 3.1 · 29 December 2026 · No new filming required

**First research question** — Given exact measurements, can the proposed rules distinguish a pedestrian looking toward the sign from one looking just beyond it? Test this in a simple Unity scene. Then repeat the same trials with estimates from rendered video to measure how perception errors affect the result.

**First deliverable** — A pedestrian counter tested on existing morning and afternoon footage, plus a separate billboard-viewing prototype evaluated in Unity. Report both results separately.

The recordings were made near the intended upper edge of a hypothetical sign. Camera geometry is uncertain and no sign was present. A pedestrian could look toward that location for many reasons. Leave billboard attention labels unavailable throughout these recordings, including when a person looks away. A virtual overlay cannot establish what attracted someone’s attention.

## Architecture and evaluation

| Layer | Responsibility |
|---|---|
| 1 · Perception | Estimate tracks, positions, body landmarks and head rotation from video. Record the source, timestamp and availability of each measurement. |
| 2 · Analysis | Estimate movement and torso direction, locate the head and test whether a viewing ray intersects the sign. |
| 3 · Decision | Combine evidence over time, estimate viewing episodes and report uncertainty. |

Use the same measurement format for two independent tests. In the first, a test adapter reads exact measurements exported by Unity and passes them directly to layers 2 and 3. In the second, layer 1 processes rendered pixels. Keep Unity track labels, scripted intent and raycast results separate for evaluation. Never give the video models simulator truth or pass expected answers to the decision rules.

## 1 · Establish tracking and preserve a real-video baseline

- [x] Use timestamp-based video sampling and report decoded frames, processed samples, elapsed time and throughput.
- [x] Implement and test elapsed-time limits for confirmed tracks. Show predictions for up to 1 second and retain an identity for matching for up to 3 seconds. Keep measured positions separate from predictions.
- [x] Check the tracking changes on `Afternoon1.mp4` and test irregular camera timing with synthetic inputs. These checks cover timing and saved records. Pedestrian counting accuracy still needs manual evaluation.

Preserve the following baseline alongside prototype work. Reserve evaluation footage before tuning. Manual scoring can proceed in parallel with the Unity pilot.

- [ ] Inventory recording sessions, native resolution, timestamps, camera movement, zoom and known metadata. Mark unknown parameters explicitly. Keep each distinct camera setup separate.
- [ ] Select one short development clip. Draw a line across the walking path and count crossings by direction manually. Count a sustained crossing once, ignoring jitter. Define how to handle return crossings before scoring. Report passages, since the same person can return.
- [ ] Reserve independent recordings for evaluation before extracting frames. If there are only two sessions, develop on one and reserve the other. Report that time of day and session are confounded. If only one is usable, separate contiguous blocks with a gap and describe the result as within-session.
- [ ] Run the current detector and tracker. Compare manual crossings with predictions, recording misses, duplicates, absolute count error and speed. Use complete clips for tracking. Annotate boxes on a small frame sample for detection.
- [ ] Measure head width in pixels, box height, blur and occlusion across image regions. Use pixel-size bands for real footage. Leave physical distances unverified unless independently calibrated.

## 2 · Record when pose estimation uses a prediction

- [x] Add `ESTIMATE_POSE_ON_PREDICTIONS`, enabled by default, and record its value in run metadata. Switching it off keeps tracking, crowd counts and box display active.
- [x] In `analysis.csv`, mark a tracked box as `matched` when the detector supplied a measurement on this sample and `predicted` otherwise. Keep `observation.csv` limited to detector measurements.
- [x] Record `pose_status` as `detected` when the model returns keypoints, `no_pose` when it returns none, or `skipped` when the setting or an invalid crop prevents inference. A returned pose alone does not establish keypoint accuracy or identity.
- [x] Test both modes on the same synthetic sequence, including a frame with no detections. Verify that skipped tracks lose old poses and body orientations and that counts, movements and observations remain identical.

## 3 · Complete the low-cost checks in shadow mode

- [ ] Estimate movement from changes in measured pixel positions over time. Test the assumption that increasing image Y indicates approach when the camera is mounted on the sign. Include stationary, lateral and departing pedestrians.
- [ ] Check position, distance and shoulder orientation. Treat left–right shoulder ordering as experimental. Record missing or unreliable evidence as unknown.
- [ ] Log each check independently and continue to head analysis even when a check fails. Measure how many genuine scripted looks each proposed filter would discard before enabling it.

## 4 · Define and implement head-pose estimation

- [ ] Define the head origin, rotation conventions, units, confidence and unavailable state shared by video estimates and the Unity test adapter. Keep head position and head rotation separate.
- [ ] Implement the head model, including crop coordinates and conversion to a direction in the billboard coordinate system. Check known rotations and missing landmarks.
- [ ] Begin stages 5–7 with exact head rotations as soon as the measurement format is defined. The trained head model is needed for the rendered-video comparison in stage 8.

## 5 · Build a controlled Unity pilot

- [ ] Start with one rigged pedestrian, a flat walkway, a configurable sign, a fixed camera near its upper edge and constant lighting. Remove occlusions and added noise. Record the scene seed, camera parameters and sign bounds.
- [ ] Pair identical paths with different head turns. Include approaching, stationary, sideways and departing pedestrians. Compare looking at the camera, the sign center and just beyond an edge. Include a turn toward the sign while walking away.
- [ ] Export timestamped poses and trajectories with stable IDs. Save scripted look intervals, head-ray hits and eye-ray hits separately. Without independent eye control, limit conclusions to head direction.

## 6 · Validate geometry and decision rules with exact measurements

- [ ] Map Unity coordinates to X right, Y up, Z outward with the sign at Z = 0. Keep original pixel coordinates through resizing and cropping. Store camera and sign assumptions in BILLBOARD_CONFIG and decision thresholds in ATTENTION_CONFIG.
- [ ] For head origin H and unit direction d, compute t = −Hz / dz. Handle nearly parallel rays and t ≤ 0. Check the intersection against the finite rectangle and test obstructions. Compare Python results with Unity’s independent first-hit raycast on center, corner, near-miss and occluded cases.
- [ ] Run the low-cost checks and decision rules on exact measurements. For each disagreement, identify whether geometry, a gate or missing information explains the result. Add regression cases for reproducible failures.

## 7 · Develop and evaluate the attention score under ideal conditions

- [ ] Define how the score combines measurements, handles missing evidence and marks the start and end of a viewing episode. Write down what the score means before setting any thresholds.
- [ ] Compare movement alone, torso direction, head direction and combined evidence on the same paired trials. Return toward, away or unknown. Use timestamps to measure duration and count repeated looks separately from the number of tracks with a look.
- [ ] Define the target for each comparison. Score head direction against Unity head rays and evaluate eye direction only where independent eye movement is available. Report disagreement with scripted intent separately.
- [ ] Report missed episodes, false positives, precision, coverage and duration error. Include positive episodes with no usable observations. Record thresholds before running held-out scenarios.

**Decision before model tuning** — If the rules fail with exact inputs, revise the assumptions or narrow the claim. If two scenarios supply identical inputs but require different answers, document the ambiguity and return unknown where the evidence is insufficient. Preserve the ideal results as the comparison for stage 8.

## 8 · Repeat the trials using rendered video

- [ ] Export 100 pilot frames in short sequences with timestamps, seed, camera parameters, sign bounds, track IDs, YOLO-format boxes, occlusion, head pose and gaze if available. Inspect overlays and verify ID continuity.
- [ ] Process those frames through the video pipeline with the same decision settings as stage 7. Compare each layer with its exact-input result to locate detection, tracking, keypoint and head-rotation errors.
- [ ] Include 20, 30, 40 and 45 m virtual trials. Report results by true distance and head size in pixels. Check whether the image contains enough detail to distinguish the paired head turns.

## 9 · Measure robustness and keypoint reliability

- [ ] Add a second pedestrian, then crowds, occlusion, motion blur, lighting changes and varied garments. Change one condition at a time before combining them. Vary mounting offset, pitch, height and field of view across plausible scenarios.
- [ ] Compare estimated landmark positions with known projected joints. Separate visible and covered landmarks, including shoulders and facial landmarks. Report error, confidence and the fraction of usable estimates for each group. Check whether confident estimates remain accurate under covering.
- [ ] Add cyclists and motorcyclists. Compare detection misses, incorrect rider counts and track interruptions by speed and box size before changing tracking settings.
- [ ] Remove the sign in a separate Unity scene and compare body sizes, head widths and trajectories with development footage. Similar image appearance cannot establish a unique camera calibration.

## 10 · Improve perception where measurements show a need

- [ ] Investigate distant pedestrians at the far intersection and riders counted as pedestrians. Separate detector misses, failed track confirmation and lost tracks. Compare the current model, larger pretrained models, higher inference resolution and tiled inference on the same labeled development samples. Check duplicate detections at tile boundaries.
- [ ] Compare pose and head models using landmark and rotation errors, including covered landmarks, alongside the number of returned poses. Evaluate the effect of using predicted boxes on the same clips.

If measured failures justify fine-tuning, run a small training experiment.

- [ ] Start with 500–1,000 varied frames. Prioritize observed failures such as overlapping people, small heads, motion blur and long garments. Use short sequences for motion. Hold out entire environments, avatars and trajectories for simulation tests.
- [ ] Compare the existing model with a synthetic fine-tune. If real development labels suffice, add real-only and mixed training runs. Keep the same starting weights, evaluation clips and comparable training budgets. Track annotation and rendering time.
- [ ] Select on development clips. Expand only if fewer missed passages justify the work without extra duplicates. Otherwise keep Unity for geometry tests. Freeze settings before running the reserved real session. Report regressions as well as improvements.

### Integrate and report the first deliverable

- [ ] Trace one original frame through detection, tracking and shadow logging. Match recording, run, track and frame IDs. Keep uncertain signals from automatically discarding pedestrians.
- [ ] Report simulated missed episodes, precision, coverage and duration error by true distance and head size. Include positive episodes with no usable observations. Compare performance as camera assumptions deviate from simulator truth.
- [ ] Replay old videos with attention scoring disabled. A separate hypothetical-sign diagnostic may show how predictions change across assumed configurations. Exclude these outputs from audience totals and training labels.

| Output | Available evidence | Limit |
|---|---|---|
| Passage counts | Manually checked old videos | Applies to recorded viewpoints |
| Distance and sign intersection | Known Unity geometry | Real-world metric accuracy unverified |
| Likely viewing episodes | Held-out scripted scenes | Real audience accuracy unknown |

**Completion criterion for stages 1–10** — Deliver a reproducible crossing-count report, a Unity test suite and a separate simulated viewing report. Leave real viewer count and viewing rate unavailable. If representative labeled footage becomes available later, evaluate it independently before claiming real viewing accuracy. No field pilot is required to complete this prototype.

## 11 · Profile and optimize the pipeline | After the first deliverable

Until this stage, collect overall processing statistics only. Use development clips for optimization and keep the reserved evaluation recordings out of tuning.

- [ ] Establish a repeatable baseline on quiet and crowded scenes. Record hardware, model versions, resolution, sampling rate and preview settings. Measure processed samples per second, video seconds covered per second of execution, latency per sample and peak GPU memory.
- [ ] Add optional component-level profiling for decoding, detection, appearance feature extraction, tracking, pose estimation, orientation analysis, visualization and CSV writing. Separate startup and warm-up from steady processing.
- [ ] Account for asynchronous CUDA execution. Use GPU events to time GPU work and a monotonic clock for CPU work and elapsed time. Measure profiling overhead by repeating the run with profiling disabled.
- [ ] Optimize the largest measured bottleneck first. Change one variable at a time and repeat the same clips. If a filtering rule skips expensive inference, record how often it fires and which observations it would exclude.
- [ ] Compare results with profiling disabled. Check frame selection, timestamps, missed and duplicate crossings, and track continuity. Evaluate any effect on viewing episodes separately in Unity.

**Completion criterion** — Document a reproducible before-and-after comparison with speed, memory use and accuracy metrics. Explain which changes were kept or rejected and why. Retain the baseline if no change offers a worthwhile improvement.
