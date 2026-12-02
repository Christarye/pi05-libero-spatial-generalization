import json
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

RAW = Path("data/lora/oracle_raw")
DIAG = Path("data/lora/oracle_diagnostics")

accepted = []
rejected = Counter()
groups = defaultdict(list)

for group in ["standard", "swap"]:

    tag = f"oracle_v2_train_{group}"

    reports = sorted(
        (DIAG / tag).glob("*.json")
    )

    assert len(reports) == 40, (
        tag, len(reports)
    )

    seen = set()

    for report in reports:

        d = json.loads(report.read_text())

        key = (
            d["task_id"],
            d["episode_id"],
            d["attempt"],
        )

        assert key not in seen, key
        seen.add(key)

        if not d["success"]:
            rejected[group, d["reason"]] += 1
            continue

        records = d["records"]

        assert len(records) == d["num_steps"]

        first_success = next(
            (
                i + 1
                for i, r in enumerate(records)
                if r["predicate_after"]
            ),
            None,
        )

        if first_success is None or first_success > 220:
            rejected[group, "over_budget"] += 1
            continue

        usable = min(len(records), 220)

        # Check stable placement and release near cutoff.
        tail = records[max(0, usable-5):usable]

        stable = all(
            r["predicate_after"]
            and not r["left_contact"]
            and not r["right_contact"]
            for r in tail
        )

        # The next pre-action contact state corresponds
        # to the state after the cutoff action.
        if usable < len(records):
            nxt = records[usable]
            stable = stable and not (
                nxt["left_contact"]
                or nxt["right_contact"]
            )

        if not stable:
            rejected[group, "unstable_at_cutoff"] += 1
            continue

        path = RAW / (report.stem + ".npz")

        assert path.is_file(), path

        with np.load(path) as x:

            n = len(x["actions"])

            assert n == len(records)

            assert x["image"].shape == (
                n, 224, 224, 3
            )

            assert x["wrist_image"].shape == (
                n, 224, 224, 3
            )

            assert x["state"].shape == (n, 8)
            assert x["actions"].shape == (n, 7)

            assert x["image"].dtype == np.uint8
            assert x["wrist_image"].dtype == np.uint8

            assert np.isfinite(x["state"]).all()
            assert np.isfinite(x["actions"]).all()

            assert np.abs(x["actions"]).max() <= 1.00001

            assert int(x["fps"]) == 20

            assert int(x["task_id"]) == d["task_id"]
            assert int(x["episode_id"]) == d["episode_id"]

            assert 0 <= int(x["episode_id"]) <= 9

            assert str(x["group"].item()) == group

            assert str(x["teacher"].item()) == (
                "pi05_plus_oracle_v2"
            )

            row = {
                "file": str(path),
                "group": group,
                "task_id": int(x["task_id"]),
                "episode_id": int(x["episode_id"]),
                "attempt": d["attempt"],
                "frames": usable,
                "original_frames": n,
                "first_success": first_success,
                "goal_cm": d["final_goal_cm"],
            }

            accepted.append(row)

            groups[group, row["task_id"]].append(row)

    expected = {
        (t, e, a)
        for t in [7, 9]
        for e in range(10)
        for a in range(2)
    }

    assert seen == expected, (tag, seen ^ expected)

print("\n===== APPROVED DATA =====")

for (group, tid), rows in sorted(groups.items()):

    print(
        group,
        "Task", tid,
        "episodes=", len(rows),
        "unique_states=", len({
            r["episode_id"] for r in rows
        }),
        "frames=", sum(r["frames"] for r in rows),
        "mean_steps=", round(
            mean(r["frames"] for r in rows), 2
        ),
    )

print("\n===== REJECTED =====")

for key, value in rejected.items():
    print(key, value)

print("\n===== TOTAL =====")

print("Approved episodes:", len(accepted))
print("Approved frames:", sum(
    r["frames"] for r in accepted
))

output = Path(
    "data/lora/oracle_approved_manifest.json"
)

output.write_text(
    json.dumps(accepted, indent=2)
)

print("[PASS] Manifest:", output)
