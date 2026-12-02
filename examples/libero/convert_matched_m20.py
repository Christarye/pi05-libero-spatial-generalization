import json
from pathlib import Path

import numpy as np

from lerobot.common.datasets.lerobot_dataset import (
    LeRobotDataset,
    HF_LEROBOT_HOME,
)

datasets = [
    (
        "m1_standard_m20_manifest.json",
        "local/pi05_oracle_standard_m20",
    ),
    (
        "m2_counterfactual_m20_manifest.json",
        "local/pi05_oracle_cf_m20",
    ),
]

for manifest, repo_id in datasets:

    rows = json.loads(
        (Path("data/lora") / manifest).read_text()
    )

    assert len(rows) == 20

    output = Path(HF_LEROBOT_HOME) / repo_id

    assert not output.exists(), (
        f"Output already exists: {output}"
    )

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type="panda",
        fps=20,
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

    total = 0

    for r in rows:

        with np.load(r["file"]) as d:

            n = r["frames"]

            assert 0 < n <= len(d["actions"])
            assert n <= 220

            images = d["image"][:n]
            wrists = d["wrist_image"][:n]
            states = d["state"][:n]
            actions = d["actions"][:n]

            task = str(d["task"].item())

            for i in range(n):

                dataset.add_frame({
                    "image": images[i],
                    "wrist_image": wrists[i],
                    "state": states[i].astype(np.float32),
                    "actions": actions[i].astype(np.float32),
                    "task": task,
                })

            dataset.save_episode()

            total += n

            print(
                "[CONVERTED]",
                repo_id,
                Path(r["file"]).name,
                n,
                flush=True,
            )

    assert total == sum(
        r["frames"] for r in rows
    )

    print("\n===== DATASET COMPLETE =====")
    print("Repo:", repo_id)
    print("Episodes:", len(rows))
    print("Frames:", total)
    print("Output:", output)

print("\n[PASS] Both datasets converted")
