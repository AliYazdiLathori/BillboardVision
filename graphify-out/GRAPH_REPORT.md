# Graph Report - BillboardVision  (2026-12-22)

## Corpus Check
- Corpus is ~17,242 words - fits in a single context window. You may not need a graph.

## Summary
- 344 nodes · 548 edges · 20 communities (8 shown, 12 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 17 edges (avg confidence: 0.89)
- Token cost unavailable. Agent usage was not exposed. The zeros in cost.json are placeholders.
- Graph health warning — 99 dangling edges and 56 collapsed edges in the undirected extraction.

## Community Hubs (Navigation)
- Shadow Logging
- Pipeline and CSV Storage
- Billboard Geometry
- Video and Detection
- Track Assignment
- Shoulder Checks
- Track Lifecycle
- Project Roadmap and Guidelines
- Head Position
- Camera Projection
- Appearance Encoder
- Feature Matching
- Kalman Filter
- Head Pose
- Project Metadata

## God Nodes (most connected - your core abstractions)
1. `CameraGeometry` - 15 edges
2. `Track` - 15 edges
3. `HeadPositionEstimator` - 12 edges
4. `ShadowObserver` - 12 edges
5. `ShadowLogger` - 11 edges
6. `Synthetic first roadmap` - 11 edges
7. `KalmanFilter` - 10 edges
8. `ShoulderChecker` - 9 edges
9. `horizontal_angular_distance_to_billboard()` - 9 edges
10. `video_process()` - 9 edges

## Surprising Connections (you probably didn't know these)
- `Unity separation` --conceptually_related_to--> `Unity pilot`  [INFERRED]
  AGENTS.md → docs/BillboardVision-roadmap-v3.md
- `Audience analytics` --conceptually_related_to--> `Simulated viewing episodes`  [INFERRED]
  README.md → docs/BillboardVision-roadmap-v3.md
- `ShadowObserver` --uses--> `ShoulderChecker`  [INFERRED]
  src/processing/shadow_mode.py → src/analysis/shoulder_check.py
- `ShadowObserver` --uses--> `CameraGeometry`  [INFERRED]
  src/processing/shadow_mode.py → src/geometry/camera_geometry.py
- `ShadowObserver` --uses--> `HeadPositionEstimator`  [INFERRED]
  src/processing/shadow_mode.py → src/geometry/head_position.py

## Import Cycles
- None detected.

## Communities (20 total, 12 thin omitted)

### Community 0 - "Shadow Logging"
Cohesion: 0.07
Nodes (13): _base_type(), _cell(), export_label_sheet(), _get(), _json_default(), _keypoints_to_json(), _number(), read_shadow_log() (+5 more)

### Community 1 - "Pipeline and CSV Storage"
Cohesion: 0.07
Nodes (5): BodyOrientationEstimator, PoseEstimator, CSVStorage, create_yolo_detector(), YOLODetector

### Community 2 - "Billboard Geometry"
Cohesion: 0.11
Nodes (14): _angle_to_edge(), angular_distance_to_billboard(), get_billboard_center(), get_billboard_corners(), needed_view_angles(), angle_between(), _cross2(), gaze_hit_point() (+6 more)

### Community 3 - "Video and Detection"
Cohesion: 0.09
Nodes (9): _end_video(), _record_movement_data(), resize_for_display(), video_process(), Detection, detect_human(), draw_pose_batch(), draw_single_pose() (+1 more)

### Community 4 - "Track Assignment"
Cohesion: 0.11
Nodes (7): iou(), iou_cost(), gate_cost_matrix(), matching_cascade(), min_cost_matching(), Tracker, gated_metric()

### Community 7 - "Project Roadmap and Guidelines"
Cohesion: 0.14
Nodes (20): Agent instructions, Approval procedure, Data protection, Unity separation, ATTENTION_CONFIG, BILLBOARD_CONFIG, Directional passage counting, Held out recordings (+12 more)

### Community 10 - "Appearance Encoder"
Cohesion: 0.16
Nodes (8): create_box_encoder(), encoder(), extract_image_patch(), generate_detections(), ImageEncoder, main(), parse_args(), _run_in_batches()

### Community 11 - "Feature Matching"
Cohesion: 0.15
Nodes (5): _cosine_distance(), NearestNeighborDistanceMetric, _nn_cosine_distance(), _nn_euclidean_distance(), _pdist()

## Knowledge Gaps
- **6 isolated node(s):** `billboardvision`, `Approval procedure`, `Data protection`, `High angle adaptation`, `Synthetic training` (+1 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 153 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Track` connect `Track Lifecycle` to `Track Assignment`?**
  _High betweenness centrality (0.103) - this node is a cross-community bridge._
- **Are the 5 inferred relationships involving `ShadowObserver` (e.g. with `ShoulderChecker` and `ShadowLogger`) actually correct?**
  _`ShadowObserver` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `billboardvision`, `Approval procedure`, `Data protection` to the rest of the system?**
  _6 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Shadow Logging` be split into smaller, more focused modules?**
  _Cohesion score 0.07399577167019028 - nodes in this community are weakly interconnected._
- **Why does `CameraGeometry` connect `Camera Projection` to `Shadow Logging`, `Shoulder Checks`, `Head Position`?**
  _High betweenness centrality (0.092) - this node is a cross-community bridge._
- **Should `Pipeline and CSV Storage` be split into smaller, more focused modules?**
  _Cohesion score 0.07394957983193277 - nodes in this community are weakly interconnected._
- **Why does `ShadowObserver` connect `Shadow Logging` to `Pipeline and CSV Storage`, `Shoulder Checks`, `Head Position`, `Camera Projection`?**
  _High betweenness centrality (0.079) - this node is a cross-community bridge._