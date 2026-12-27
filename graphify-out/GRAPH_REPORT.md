# Graph Report - BillboardVision  (2026-12-28)

## Corpus Check
- Corpus is ~18,924 words - fits in a single context window. You may not need a graph.

## Summary
- Graphify analyzed 794 unique connections. The JSON preserves all 847 relationships, including the 53 additional links between the same pairs. No endpoints are missing.
- The initial extraction had 124 unresolved external references. The graph includes explicit nodes for these imports and dependencies.
- The update reused three unchanged documents. It includes 16 inferred method calls based on the objects passed into the pipeline. No external model tokens were billed by Graphify.
- Symbol extraction was limited for pyproject.toml, src/config/camera_billboard.py and src/config/setting.py. Check the source files for configuration values.
- 424 nodes · 794 edges · 21 communities (9 shown, 12 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 61 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f304cebd`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- CSV Storage and Tests
- Detection and Tracking
- Video Processing and Display
- Tracking and Numerical Operations
- Pipeline Imports
- Head and Shoulder Geometry
- Billboard Geometry
- Shadow Analysis and Tests
- Video Processing Tests
- Project Roadmap and Guidelines
- Camera Projection
- Track Lifecycle
- Appearance Encoder
- Kalman Filter
- Python Dependencies
- Head Pose

## God Nodes (most connected - your core abstractions)
1. `CSVStorage` - 33 edges
2. `VideoProcessTests` - 30 edges
3. `ShadowObserver` - 24 edges
4. `video_process()` - 22 edges
5. `Track` - 18 edges
6. `Tracker` - 17 edges
7. `detect_human()` - 17 edges
8. `TrackingTests` - 17 edges
9. `CameraGeometry` - 15 edges
10. `main()` - 14 edges

## Surprising Connections (you probably didn't know these)
- `ShadowModeTests` --uses--> `CSVStorage`  [INFERRED]
  tests/test_shadow_mode.py → src/database/csv_storage.py
- `VideoProcessTests` --uses--> `CSVStorage`  [INFERRED]
  tests/test_video_process.py → src/database/csv_storage.py
- `VideoProcessTests` --uses--> `ShadowObserver`  [INFERRED]
  tests/test_video_process.py → src/processing/shadow_mode.py
- `VideoProcessTests` --uses--> `NearestNeighborDistanceMetric`  [INFERRED]
  tests/test_video_process.py → src/tracking/deep_sort/nn_matching.py
- `VideoProcessTests` --uses--> `Tracker`  [INFERRED]
  tests/test_video_process.py → src/tracking/deep_sort/tracker.py

## Import Cycles
- None detected.

## Communities (21 total, 12 thin omitted)

### Community 0 - "CSV Storage and Tests"
Cohesion: 0.08
Nodes (5): _create_run_directory(), CSVStorage, CSVStorageTests, PipelineStorageTests, read_csv()

### Community 1 - "Detection and Tracking"
Cohesion: 0.08
Nodes (5): Detection, NearestNeighborDistanceMetric, Tracker, detect_human(), TrackingTests

### Community 2 - "Video Processing and Display"
Cohesion: 0.09
Nodes (14): main(), resolve_device(), BodyOrientationEstimator, PoseEstimator, calculate_sample_time(), _end_video(), _observation_rows(), _preview_bounds() (+6 more)

### Community 3 - "Tracking and Numerical Operations"
Cohesion: 0.09
Nodes (12): iou(), iou_cost(), gate_cost_matrix(), matching_cascade(), min_cost_matching(), _cosine_distance(), _nn_cosine_distance(), _nn_euclidean_distance() (+4 more)

### Community 6 - "Billboard Geometry"
Cohesion: 0.11
Nodes (13): _angle_to_edge(), angular_distance_to_billboard(), get_billboard_center(), get_billboard_corners(), needed_view_angles(), angle_between(), _cross2(), gaze_hit_point() (+5 more)

### Community 7 - "Shadow Analysis and Tests"
Cohesion: 0.13
Nodes (5): ShoulderChecker, ShoulderResult, ShadowObserver, person(), ShadowModeTests

### Community 9 - "Project Roadmap and Guidelines"
Cohesion: 0.14
Nodes (20): Agent instructions, Approval procedure, Data protection, Unity separation, ATTENTION_CONFIG, BILLBOARD_CONFIG, Directional passage counting, Held out recordings (+12 more)

### Community 12 - "Appearance Encoder"
Cohesion: 0.16
Nodes (8): create_box_encoder(), encoder(), extract_image_patch(), generate_detections(), ImageEncoder, main(), parse_args(), _run_in_batches()

### Community 14 - "Python Dependencies"
Cohesion: 0.22
Nodes (9): billboardvision, imutils, numpy, opencv-python, scipy, tensorflow-cpu, torch, torchvision (+1 more)

## Knowledge Gaps
- **13 isolated node(s):** `Approval procedure`, `Data protection`, `High angle adaptation`, `Synthetic training`, `Shadow logging` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 166 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CSVStorage` connect `CSV Storage and Tests` to `Video Processing and Display`, `Pipeline Imports`, `Shadow Analysis and Tests`, `Video Processing Tests`?**
  _High betweenness centrality (0.149) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `CSVStorage` (e.g. with `CSVStorageTests` and `PipelineStorageTests`) actually correct?**
  _`CSVStorage` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Approval procedure`, `Data protection`, `High angle adaptation` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `CSV Storage and Tests` be split into smaller, more focused modules?**
  _Cohesion score 0.08084163898117387 - nodes in this community are weakly interconnected._
- **Why does `ShadowObserver` connect `Shadow Analysis and Tests` to `Video Processing and Display`, `Pipeline Imports`, `Head and Shoulder Geometry`, `Video Processing Tests`, `Camera Projection`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `VideoProcessTests` (e.g. with `CSVStorage` and `ShadowObserver`) actually correct?**
  _`VideoProcessTests` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `Detection and Tracking` be split into smaller, more focused modules?**
  _Cohesion score 0.08461538461538462 - nodes in this community are weakly interconnected._