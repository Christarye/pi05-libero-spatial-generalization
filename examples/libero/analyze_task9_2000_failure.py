import json
from pathlib import Path

import numpy as np

ROOT = Path(
    "data/libero/evaluation/m20_2000_dev_v1"
)

MODELS = [
    "M0_baseline",
    "M1_standard",
    "M2_counterfactual",
]

for model in MODELS:

    files = sorted(
        (ROOT / model).glob(
            "swap_task_09_*_trace.json"
        )
    )

    assert len(files) == 10

    rows = []

    print("\n=====", model, "=====")

    for p in files:

        t = json.loads(p.read_text())
        m = t["metrics"]

        states = t["states"]

        bowl = np.asarray([
            s["bowl"] for s in states
        ]) * 100

        plate = np.asarray([
            s["plate"] for s in states
        ]) * 100

        ramekin = np.asarray([
            s["ramekin"] for s in states
        ]) * 100

        prior = np.asarray(
            t["prior_xy"]
        ) * 100

        grasp = m["grasp_step"]

        if grasp is None:
            print(t["episode_id"], "NO GRASP")
            continue

        gd = np.linalg.norm(
            bowl[:, :2] - plate[:, :2],
            axis=1,
        )

        pd = np.linalg.norm(
            bowl[:, :2] - prior,
            axis=1,
        )

        # Initial horizontal transport direction:
        # first 5 cm net XY displacement after grasp.
        start = bowl[grasp, :2]

        displacement = (
            bowl[grasp:, :2] - start
        )

        indices = np.flatnonzero(
            np.linalg.norm(
                displacement, axis=1
            ) >= 5.0
        )

        early_dx = None
        early_dy = None
        early_cos = None

        if len(indices):

            v = displacement[indices[0]]

            target = (
                plate[grasp, :2] - start
            )

            early_dx = float(v[0])
            early_dy = float(v[1])

            early_cos = float(
                np.dot(v, target)
                / (
                    np.linalg.norm(v)
                    * np.linalg.norm(target)
                    + 1e-8
                )
            )

        total_dx = float(
            bowl[-1, 0] - bowl[grasp, 0]
        )

        target_dx = float(
            plate[grasp, 0] - bowl[grasp, 0]
        )

        near_goal = bool(
            np.min(gd[grasp:]) < 5.0
        )

        near_prior = bool(
            np.min(pd[grasp:]) < 5.0
        )

        final_ramekin = float(
            np.linalg.norm(
                bowl[-1, :2]
                - ramekin[-1, :2]
            )
        )

        row = {
            "ep": t["episode_id"],
            "final_goal": float(gd[-1]),
            "min_goal": float(
                np.min(gd[grasp:])
            ),
            "final_prior": float(pd[-1]),
            "final_ramekin": final_ramekin,
            "target_dx": target_dx,
            "actual_dx": total_dx,
            "early_dx": early_dx,
            "early_dy": early_dy,
            "early_cos": early_cos,
            "ever_near_goal": near_goal,
            "ever_near_prior": near_prior,
            "final_contact": (
                states[-1]["left_contact"]
                or states[-1]["right_contact"]
            ),
            "final_z_offset": float(
                bowl[-1, 2] - plate[-1, 2]
            ),
        }

        rows.append(row)

        print(
            "EP", row["ep"],
            "GD=", round(row["final_goal"], 2),
            "MinGD=", round(row["min_goal"], 2),
            "Prior=", round(row["final_prior"], 2),
            "Ramekin=", round(
                row["final_ramekin"], 2
            ),
            "TargetDX=", round(target_dx, 2),
            "ActualDX=", round(total_dx, 2),
            "EarlyDX=", early_dx,
            "EarlyCos=", early_cos,
            "NearGoal=", near_goal,
            "NearPrior=", near_prior,
            "FinalContact=", row["final_contact"],
            "FinalZ=", round(
                row["final_z_offset"], 2
            ),
        )

    print("\n----- SUMMARY -----")

    for key in [
        "final_goal",
        "min_goal",
        "final_prior",
        "final_ramekin",
        "target_dx",
        "actual_dx",
        "early_dx",
        "early_dy",
        "early_cos",
    ]:

        values = [
            r[key] for r in rows
            if r[key] is not None
        ]

        if values:
            print(
                key,
                round(float(np.mean(values)), 3),
                "n=", len(values),
            )

    for key in [
        "ever_near_goal",
        "ever_near_prior",
        "final_contact",
    ]:

        print(
            key,
            sum(r[key] for r in rows),
            "/", len(rows),
        )
