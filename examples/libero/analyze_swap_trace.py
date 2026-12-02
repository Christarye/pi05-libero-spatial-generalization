import csv
import json
import math
from pathlib import Path

root = Path("data/libero/traces/swap_trace_01")

traces = {}

for p in sorted(root.glob("*_trace.json")):

    t = json.loads(p.read_text())

    key = (
        t["group"],
        t["task_id"],
        t["episode_id"],
    )

    assert key not in traces

    assert len(t["steps"]) == t["num_steps"]

    traces[key] = t

BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"


def xy_distance(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1],
    ) * 100


summary = []
timeline = []

for key, t in sorted(traces.items()):

    group, tid, ep = key

    std = traces.get(
        ("standard", tid, ep)
    )

    if std is None:
        print("[SKIP] Missing standard reference:", key)
        continue

    old_plate = std["initial"]["objects"][PLATE]

    initial_bowl = t["initial"]["objects"][BOWL]

    records = []

    for s in t["steps"]:

        after = s["after"]
        objects = after["objects"]

        bowl = objects[BOWL]
        plate = objects[PLATE]
        ramekin = objects[RAMEKIN]

        row = {
            "group": group,
            "task_id": tid,
            "episode_id": ep,
            "step": s["step"],
            "chunk_id": s["chunk_id"],

            "goal_dist_cm":
                xy_distance(bowl, plate),

            "old_goal_dist_cm":
                xy_distance(bowl, old_plate),

            "ramekin_dist_cm":
                xy_distance(bowl, ramekin),

            "bowl_lift_cm":
                (bowl[2] - initial_bowl[2]) * 100,

            "eef_x": after["eef"][0],
            "eef_y": after["eef"][1],
            "eef_z": after["eef"][2],

            "bowl_x": bowl[0],
            "bowl_y": bowl[1],
            "bowl_z": bowl[2],

            "action_x": s["executed_action"][0],
            "action_y": s["executed_action"][1],
            "action_z": s["executed_action"][2],
            "gripper_action": s["executed_action"][6],
        }

        records.append(row)

    timeline.extend(records)

    first = t["initial"]["objects"]
    last = records[-1]

    # Heuristic, not a physical proof of grasp.
    lift_steps = [
        r["step"] for r in records
        if r["bowl_lift_cm"] >= 3.0
    ]

    first_lift = (
        lift_steps[0] if lift_steps else None
    )

    after_lift = [
        r for r in records
        if first_lift is not None
        and r["step"] >= first_lift
    ]

    record = {
        "group": group,
        "task_id": tid,
        "episode_id": ep,
        "success": int(t["success"]),
        "steps": t["num_steps"],
        "chunks": t["num_chunks"],

        "max_lift_cm": round(
            max([0.0] + [
                r["bowl_lift_cm"] for r in records
            ]), 2
        ),

        "first_lift_step": first_lift,

        "initial_goal_dist_cm": round(
            xy_distance(first[BOWL], first[PLATE]), 2
        ),

        "final_goal_dist_cm": round(
            last["goal_dist_cm"], 2
        ),

        "final_old_goal_dist_cm": round(
            last["old_goal_dist_cm"], 2
        ),

        "final_ramekin_dist_cm": round(
            last["ramekin_dist_cm"], 2
        ),

        "min_goal_after_lift_cm": round(
            min(r["goal_dist_cm"] for r in after_lift),
            2
        ) if after_lift else None,

        "min_old_goal_after_lift_cm": round(
            min(r["old_goal_dist_cm"] for r in after_lift),
            2
        ) if after_lift else None,
    }

    summary.append(record)

    print(
        f"\n===== {group.upper()} "
        f"TASK {tid} EP {ep} ====="
    )

    for k, v in record.items():

        if k not in [
            "group", "task_id", "episode_id"
        ]:
            print(f"{k}: {v}")


def write_csv(path, rows):

    if not rows:
        return

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


write_csv(root / "trajectory_summary.csv", summary)
write_csv(root / "trajectory_steps.csv", timeline)

print("\n===== COMPLETE =====")
print("Analyzed trajectories:", len(summary))
print("Recorded control steps:", len(timeline))
print("Saved:", root)
