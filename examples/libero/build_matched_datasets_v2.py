import json
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path("data/lora")

rows = json.loads(
    (ROOT / "oracle_approved_manifest.json").read_text()
)

rng = random.Random(42)

pool = defaultdict(list)

for r in rows:
    pool[r["group"], r["task_id"]].append(r)

m1 = []
m2 = []

for tid in [7, 9]:

    standard = pool["standard", tid]
    swap = pool["swap", tid]

    swap_by_ep = defaultdict(list)

    for r in swap:
        swap_by_ep[r["episode_id"]].append(r)

    best = None
    best_score = float("inf")

    for _ in range(5000):

        # Select 10 standard trajectories covering 7 states.
        selected = rng.sample(standard, 10)

        by_ep = defaultdict(list)

        for r in selected:
            by_ep[r["episode_id"]].append(r)

        if len(by_ep) != 7:
            continue

        eligible = [
            ep for ep in sorted(by_ep)
            if swap_by_ep[ep]
        ]

        if len(eligible) < 5:
            continue

        # Replace 5 trajectories from distinct states.
        replace_eps = rng.sample(eligible, 5)

        replaced = [
            rng.choice(by_ep[ep])
            for ep in replace_eps
        ]

        replaced_files = {
            r["file"] for r in replaced
        }

        shared = [
            r for r in selected
            if r["file"] not in replaced_files
        ]

        cf = [
            rng.choice(swap_by_ep[ep])
            for ep in replace_eps
        ]

        candidate_m1 = shared + replaced
        candidate_m2 = shared + cf

        f1 = sum(r["frames"] for r in candidate_m1)
        f2 = sum(r["frames"] for r in candidate_m2)

        score = abs(f1 - f2)

        if score < best_score:
            best_score = score
            best = (candidate_m1, candidate_m2)

    assert best is not None, (
        f"No valid match for Task {tid}"
    )

    a, b = best

    m1.extend(a)
    m2.extend(b)

    print(
        f"Task {tid}:",
        "M1 frames=", sum(r["frames"] for r in a),
        "M2 frames=", sum(r["frames"] for r in b),
        "difference=", best_score,
    )

assert len(m1) == len(m2) == 20

shared_files = (
    {r["file"] for r in m1}
    & {r["file"] for r in m2}
)

assert len(shared_files) == 10

for name, dataset in [
    ("m1_standard_m20", m1),
    ("m2_counterfactual_m20", m2),
]:

    assert len({
        r["file"] for r in dataset
    }) == 20

    rng.shuffle(dataset)

    path = ROOT / f"{name}_manifest.json"

    path.write_text(
        json.dumps(dataset, indent=2)
    )

    print("\n=====", name, "=====")

    for tid in [7, 9]:

        for group in ["standard", "swap"]:

            subset = [
                r for r in dataset
                if r["task_id"] == tid
                and r["group"] == group
            ]

            print(
                "Task", tid, group,
                "episodes=", len(subset),
                "frames=", sum(
                    r["frames"] for r in subset
                ),
                "states=", sorted({
                    r["episode_id"] for r in subset
                }),
            )

    print("Episodes:", len(dataset))
    print("Frames:", sum(
        r["frames"] for r in dataset
    ))

    print("Manifest:", path)

f1 = sum(r["frames"] for r in m1)
f2 = sum(r["frames"] for r in m2)

print("\n===== MATCHING SUMMARY =====")

print("M1 episodes:", len(m1))
print("M2 episodes:", len(m2))
print("Shared episodes:", len(shared_files))

print("M1 frames:", f1)
print("M2 frames:", f2)

print(
    "Relative frame difference:",
    f"{abs(f1-f2)/max(f1,f2)*100:.3f}%"
)

print("[PASS] Matched datasets created")
