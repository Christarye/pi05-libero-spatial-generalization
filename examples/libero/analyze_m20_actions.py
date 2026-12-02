import json
from pathlib import Path
from collections import defaultdict

import numpy as np

root = Path("data/lora")

rows = json.loads(
    (root / "m2_counterfactual_m20_manifest.json").read_text()
)

groups = defaultdict(list)

for r in rows:

    with np.load(r["file"]) as d:

        n = r["frames"]

        actions = d["actions"][:n]
        phases = d["phase"][:n]

        mask = phases == "TRANSPORT"

        a = actions[mask]

        assert len(a) > 0
        assert a.shape[1] == 7

        row = {
            "episode": r["episode_id"],
            "frames": n,
            "transport_frames": len(a),
            "mean_ax": float(a[:, 0].mean()),
            "mean_ay": float(a[:, 1].mean()),
            "negative_x_pct": float(
                100 * np.mean(a[:, 0] < -0.05)
            ),
            "positive_x_pct": float(
                100 * np.mean(a[:, 0] > 0.05)
            ),
            "sum_ax": float(a[:, 0].sum()),
        }

        groups[
            r["group"],
            r["task_id"],
        ].append(row)

for (group, tid), data in sorted(groups.items()):

    print("\n=====", group, "Task", tid, "=====")

    for row in data:

        print({
            k: round(v, 4)
            if isinstance(v, float) else v
            for k, v in row.items()
        })

    print("\n----- SUMMARY -----")
    print("Episodes:", len(data))
    print(
        "Transport frames:",
        sum(r["transport_frames"] for r in data),
    )

    for key in [
        "mean_ax",
        "mean_ay",
        "negative_x_pct",
        "positive_x_pct",
        "sum_ax",
    ]:

        print(
            key,
            round(
                float(np.mean([
                    r[key] for r in data
                ])),
                4,
            ),
        )
