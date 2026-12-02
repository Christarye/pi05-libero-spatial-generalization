import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

root = Path("data/libero/traces/swap_trace_01")
out = root / "figures"
out.mkdir(exist_ok=True)

BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"

traces = {}

for p in root.glob("*_trace.json"):
    t = json.loads(p.read_text())

    traces[
        t["group"],
        t["task_id"],
        t["episode_id"]
    ] = t


def positions(t, key):

    states = [t["initial"]] + [
        s["after"] for s in t["steps"]
    ]

    if key == "eef":
        return np.array([
            s["eef"] for s in states
        ]) * 100

    return np.array([
        s["objects"][key] for s in states
    ]) * 100


for tid in [7, 9]:

    for ep in [0, 1, 2]:

        std = traces["standard", tid, ep]
        swap = traces["swap", tid, ep]

        old_plate = positions(std, PLATE)[0]

        fig, axes = plt.subplots(
            2, 2, figsize=(14, 10)
        )

        for group, t in [
            ("Standard", std),
            ("Swap", swap)
        ]:

            bowl = positions(t, BOWL)
            plate = positions(t, PLATE)
            ramekin = positions(t, RAMEKIN)
            eef = positions(t, "eef")

            color = (
                "tab:blue"
                if group == "Standard"
                else "tab:red"
            )

            steps = np.arange(len(bowl))

            # Bowl XY trajectory
            ax = axes[0, 0]

            ax.plot(
                bowl[:, 0],
                bowl[:, 1],
                color=color,
                label=group
            )

            ax.scatter(
                *bowl[0, :2],
                color=color,
                marker="o"
            )

            ax.scatter(
                *bowl[-1, :2],
                color=color,
                marker="x",
                s=100
            )

            ax.scatter(
                *plate[0, :2],
                color=color,
                marker="*",
                s=220,
                label=f"{group} plate"
            )

            if group == "Swap":
                ax.scatter(
                    *ramekin[0, :2],
                    color="tab:orange",
                    marker="s",
                    s=100,
                    label="Swap ramekin"
                )

            # EEF XY trajectory
            axes[0, 1].plot(
                eef[:, 0],
                eef[:, 1],
                color=color,
                label=group
            )

            # Distance to current plate
            goal_dist = np.linalg.norm(
                bowl[:, :2] - plate[:, :2],
                axis=1
            )

            # Distance to old plate
            prior_dist = np.linalg.norm(
                bowl[:, :2] - old_plate[:2],
                axis=1
            )

            axes[1, 0].plot(
                steps, goal_dist,
                color=color,
                label=f"{group}: true goal"
            )

            if group == "Swap":

                axes[1, 0].plot(
                    steps, prior_dist,
                    color=color,
                    linestyle="--",
                    label="Swap: old goal"
                )

            # Bowl lift height
            axes[1, 1].plot(
                steps,
                bowl[:, 2] - bowl[0, 2],
                color=color,
                label=group
            )

        titles = [
            "Target Bowl XY Trajectory",
            "End-effector XY Trajectory",
            "Distance to Placement Goal",
            "Target Bowl Lift Height"
        ]

        for ax, title in zip(axes.flat, titles):
            ax.set_title(title)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=9)

        for ax in axes[0]:
            ax.set_xlabel("World X (cm)")
            ax.set_ylabel("World Y (cm)")
            ax.set_aspect("equal", adjustable="box")

        axes[1, 0].set_xlabel("Control step")
        axes[1, 0].set_ylabel("Distance (cm)")

        axes[1, 1].set_xlabel("Control step")
        axes[1, 1].set_ylabel("Lift height (cm)")

        fig.suptitle(
            f"Task {tid} | Episode {ep} | "
            f"Standard vs Position Swap",
            fontsize=16
        )

        fig.tight_layout()

        path = out / (
            f"task_{tid:02d}_episode_{ep:03d}.png"
        )

        fig.savefig(path, dpi=220)
        plt.close(fig)

        print("[SAVED]", path)

print("All figures generated.")
