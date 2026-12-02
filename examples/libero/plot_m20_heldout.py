import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(
    "data/libero/evaluation/m20_heldout_v1"
)

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

MODELS = [
    "M0_baseline",
    "M1_standard",
    "M2_counterfactual",
]

LABELS = [
    "Baseline",
    "Standard LoRA",
    "Counterfactual LoRA",
]

COLORS = [
    "#7F8C8D",
    "#3498DB",
    "#E67E22",
]

data = {}

for model in MODELS:

    data[model] = [
        json.loads(p.read_text())
        for p in sorted(
            (ROOT / model).glob("*_trace.json")
        )
    ]

    assert len(data[model]) == 120


def select(model, group):

    return [
        t["metrics"]
        for t in data[model]
        if t["group"] == group
    ]


def save(name):

    plt.tight_layout()

    plt.savefig(
        OUT / (name + ".png"),
        dpi=220,
        bbox_inches="tight",
    )

    plt.savefig(
        OUT / (name + ".pdf"),
        bbox_inches="tight",
    )

    plt.close()

    print("[SAVED]", name)


# Figure 1: Success rate

plt.figure(figsize=(8, 5))

x = np.arange(2)
width = 0.24

for i, model in enumerate(MODELS):

    values = [
        100 * np.mean([
            r["success"]
            for r in select(model, group)
        ])
        for group in ["standard", "swap"]
    ]

    bars = plt.bar(
        x + (i-1)*width,
        values,
        width,
        label=LABELS[i],
        color=COLORS[i],
    )

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width()/2,
            value + 1,
            f"{value:.0f}%",
            ha="center",
        )

plt.xticks(x, ["Standard", "Position Swap"])
plt.ylabel("Success Rate (%)")
plt.ylim(0, 115)
plt.title("VLA Spatial Generalization")
plt.legend()
save("01_success_rate")


# Figure 2 and 3: Goal distance and spatial bias

for key, ylabel, name in [
    (
        "goal_distance_cm",
        "Goal Distance (cm)",
        "02_goal_distance",
    ),
    (
        "spatial_bias_cm",
        "Spatial Bias (cm)",
        "03_spatial_bias",
    ),
]:

    values = [
        [
            r[key]
            for r in select(model, "swap")
            if r[key] is not None
        ]
        for model in MODELS
    ]

    plt.figure(figsize=(8, 5))

    boxes = plt.boxplot(
        values,
        labels=LABELS,
        patch_artist=True,
        showmeans=True,
    )

    for patch, color in zip(
        boxes["boxes"], COLORS
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    if key == "spatial_bias_cm":

        plt.axhline(
            0,
            linestyle="--",
            color="black",
            alpha=0.5,
        )

    plt.ylabel(ylabel)
    plt.title("Position Swap Evaluation")
    plt.grid(axis="y", alpha=0.2)

    save(name)


# Figure 4: Grasp and conditional placement

plt.figure(figsize=(8, 5))

x = np.arange(2)

for i, model in enumerate(MODELS):

    rows = select(model, "swap")

    grasped = [
        r for r in rows
        if r["grasp_success"]
    ]

    grasp_sr = (
        100 * len(grasped) / len(rows)
    )

    cpsr = (
        100 * np.mean([
            r["success"] for r in grasped
        ])
        if grasped else np.nan
    )

    plt.bar(
        x + (i-1)*width,
        [grasp_sr, cpsr],
        width,
        color=COLORS[i],
        label=LABELS[i],
    )

plt.xticks(
    x,
    ["Grasp SR", "Conditional Placement SR"],
)

plt.ylabel("Success Rate (%)")
plt.ylim(0, 110)
plt.title("Manipulation Capability Decomposition")
plt.legend()

save("04_grasp_and_placement")


# Figure 5 and 6: XY trajectories
# Plot the same held-out episode (episode 20) for each model.

for tid in [7, 9]:

    plt.figure(figsize=(8, 7))

    for i, model in enumerate(MODELS):

        trace = next(
            t for t in data[model]
            if t["group"] == "swap"
            and t["task_id"] == tid
            and t["episode_id"] == 20
        )

        bowl = np.asarray([
            s["bowl"] for s in trace["states"]
        ]) * 100

        status = (
            "Success"
            if trace["success"]
            else "Fail"
        )

        plt.plot(
            bowl[:, 0],
            bowl[:, 1],
            color=COLORS[i],
            linewidth=2.2,
            label=LABELS[i] + " (" + status + ")",
        )

        plt.scatter(
            bowl[-1, 0],
            bowl[-1, 1],
            marker="x",
            s=100,
            color=COLORS[i],
        )

        if i == 0:

            plate = np.asarray(
                trace["states"][0]["plate"]
            ) * 100

            prior = np.asarray(
                trace["prior_xy"]
            ) * 100

            plt.scatter(
                *bowl[0, :2],
                color="black",
                marker="o",
                s=80,
                label="Initial Bowl",
            )

            plt.scatter(
                *plate[:2],
                color="green",
                marker="*",
                s=250,
                label="Initial True Plate",
            )

            plt.scatter(
                *prior,
                color="red",
                marker="X",
                s=120,
                label="Historical Prior",
            )

    plt.xlabel("X (cm)")
    plt.ylabel("Y (cm)")
    plt.title(
        f"Task {tid} Swap - Episode 20"
    )

    plt.axis("equal")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=9)

    save(f"0{5 if tid == 7 else 6}_task_{tid}_trajectory")

print("[PASS] All figures generated")
