# Hand Pose Estimation (YOLO26-Pose)

Fine-tuning `yolo26n-pose` to find 21 hand joints on the Ultralytics `hand-keypoints` dataset.

**Status:** Phase 1 (environment and baseline recording). The analytical report is added in Phase 2, after training.

```bash
uv sync                               # create the environment
uv run python detect.py --baseline    # records runs/pose/predict/failed_attempt.mp4
uv run python detect.py               # after training: records successful_attempt.mp4
```

All code and explanations are in `hand_pose_lab.ipynb`. The baseline model was trained on COCO people (17 body joints), so it has no notion of finger joints; that is the failure the first video shows.

## Credits

The code and explanations in this repository were prepared with the help of Claude Code (AI). The webcam recording is my own. The assignment and the original code it is based on were provided by the course.
