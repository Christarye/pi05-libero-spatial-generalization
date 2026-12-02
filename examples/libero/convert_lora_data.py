from pathlib import Path
from collections import Counter

import numpy as np

from lerobot.common.datasets.lerobot_dataset import (
    LeRobotDataset,
    HF_LEROBOT_HOME,
)

REPO_ID = "local/pi05_spatial_cf_pilot"
RAW_DIR = Path("data/lora/raw")

files = sorted(
    p for p in RAW_DIR.glob("*.npz")
    if p.name.startswith(("standard_", "empty_prior_"))
)

assert files, f"No NPZ files in {RAW_DIR}"

output = Path(HF_LEROBOT_HOME) / REPO_ID

assert not output.exists(), (
    f"Output already exists: {output}"
)

episode_counts = Counter()
frame_counts = Counter()
fps_values = set()

print("===== CHECKING RAW DATA =====")

for path in files:

    with np.load(path) as d:

        n = len(d["actions"])
        group = str(d["group"].item())

        assert n > 0
        assert d["image"].shape == (n, 224, 224, 3)
        assert d["wrist_image"].shape == (n, 224, 224, 3)
        assert d["state"].shape == (n, 8)
        assert d["actions"].shape == (n, 7)

        assert d["image"].dtype == np.uint8
        assert d["wrist_image"].dtype == np.uint8

        assert np.isfinite(d["state"]).all()
        assert np.isfinite(d["actions"]).all()

        assert 0 <= int(d["episode_id"]) <= 9

        fps_values.add(int(d["fps"]))

        episode_counts[group] += 1
        frame_counts[group] += n

        print(
            "[CHECKED]",
            path.name,
            "frames=", n,
            "task=", str(d["task"].item()),
        )

assert len(fps_values) == 1, fps_values
assert episode_counts["standard"] > 0
assert episode_counts["empty_prior"] > 0

fps = fps_values.pop()

print("\n===== RAW DATA SUMMARY =====")

for group in sorted(episode_counts):
    print(
        group,
        "episodes=", episode_counts[group],
        "frames=", frame_counts[group],
    )

print("FPS:", fps)
print("Output:", output)

print("\n===== CREATING LEROBOT DATASET =====")

dataset = LeRobotDataset.create(
    repo_id=REPO_ID,
    robot_type="panda",
    fps=fps,

    features={
        "image": {
            "dtype": "image",
            "shape": (224, 224, 3),
            "names": ["height", "width", "channel"],
        },

        "wrist_image": {
            "dtype": "image",
            "shape": (224, 224, 3),
            "names": ["height", "width", "channel"],
        },

        "state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["state"],
        },

        "actions": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["actions"],
        },
    },

    image_writer_threads=4,
    image_writer_processes=0,
)

total_frames = 0

for path in files:

    with np.load(path) as d:

        images = d["image"]
        wrists = d["wrist_image"]
        states = d["state"]
        actions = d["actions"]

        task = str(d["task"].item())
        n = len(actions)

        for i in range(n):

            dataset.add_frame({
                "image": images[i],
                "wrist_image": wrists[i],
                "state": states[i].astype(np.float32),
                "actions": actions[i].astype(np.float32),
                "task": task,
            })

        dataset.save_episode()

        total_frames += n

        print(
            "[CONVERTED]",
            path.name,
            "frames=", n,
            flush=True,
        )

print("\n===== DATASET COMPLETE =====")
print("Episodes:", len(files))
print("Frames:", total_frames)
print("FPS:", fps)
print("Path:", output)
print("[PASS] LeRobot conversion complete")
