import argparse
import collections
import json
import time
from pathlib import Path

import imageio
import numpy as np

import main_swap as base


BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
RAMEKIN = "glazed_rim_porcelain_ramekin_1"

MAX_STEPS = 220
REPLAN_STEPS = 5


def historical_positions():
    """Estimate historical plate positions from training states."""

    path = Path(
        "data/lora/oracle_approved_manifest.json"
    )

    rows = json.loads(path.read_text())

    positions = collections.defaultdict(list)

    for r in rows:

        if r["group"] != "standard":
            continue

        assert 0 <= r["episode_id"] <= 9

        with np.load(r["file"]) as d:
            scene = json.loads(
                str(d["initial_scene"].item())
            )

        positions[
            r["task_id"],
            r["episode_id"],
        ].append(
            scene["objects"][PLATE][:2]
        )

    result = {}

    for tid in [7, 9]:

        states = [
            np.mean(v, axis=0)
            for (task, ep), v in positions.items()
            if task == tid
        ]

        assert states, tid

        result[tid] = np.mean(states, axis=0)

        print(
            "[HISTORICAL PRIOR]",
            "Task", tid,
            "states=", len(states),
            "XY cm=", result[tid] * 100,
            flush=True,
        )

    return result


def object_pos(env, name):

    obj = env.env.objects_dict[name]

    bid = env.sim.model.body_name2id(
        obj.root_body
    )

    return env.sim.data.body_xpos[bid].copy()


def geom_ids(env, names):

    return {
        env.sim.model.geom_name2id(n)
        for n in names
    }


def make_contact_tracker(env):

    robot = env.env.robots[0]

    bowl = env.env.objects_dict[BOWL]
    plate = env.env.objects_dict[PLATE]

    return {
        "bowl": geom_ids(env, bowl.contact_geoms),

        "plate": geom_ids(env, plate.contact_geoms),

        "left": geom_ids(
            env,
            robot.gripper.important_geoms[
                "left_finger"
            ],
        ),

        "right": geom_ids(
            env,
            robot.gripper.important_geoms[
                "right_finger"
            ],
        ),
    }


def snapshot(env, obs, tracker):

    pairs = []

    for i in range(env.sim.data.ncon):

        c = env.sim.data.contact[i]

        pairs.append({
            int(c.geom1),
            int(c.geom2),
        })

    def contact(a, b):

        return any(
            bool(p & tracker[a])
            and bool(p & tracker[b])
            for p in pairs
        )

    return {
        "bowl": object_pos(env, BOWL).tolist(),
        "plate": object_pos(env, PLATE).tolist(),
        "ramekin": object_pos(env, RAMEKIN).tolist(),

        "eef": np.asarray(
            obs["robot0_eef_pos"]
        ).tolist(),

        "eef_quat": np.asarray(
            obs["robot0_eef_quat"]
        ).tolist(),

        "gripper_qpos": np.asarray(
            obs["robot0_gripper_qpos"]
        ).tolist(),

        "left_contact": contact("bowl", "left"),
        "right_contact": contact("bowl", "right"),
        "plate_contact": contact("bowl", "plate"),

        "success": bool(env.check_success()),
    }


def robot_state(obs):

    return np.concatenate([
        obs["robot0_eef_pos"],

        base._quat2axisangle(
            obs["robot0_eef_quat"].copy()
        ),

        obs["robot0_gripper_qpos"],
    ]).astype(np.float32)


def rollout(env, obs, client, prompt, video_path):

    tracker = make_contact_tracker(env)

    states = [
        snapshot(env, obs, tracker)
    ]

    actions = []
    chunks = []
    infer_times = []

    queue = collections.deque()

    success = False
    reason = "timeout"

    writer = None

    try:

        if video_path is not None:

            writer = imageio.get_writer(
                str(video_path),
                fps=20,
            )

            writer.append_data(
                base.raw_image(obs)
            )

        for step in range(MAX_STEPS):

            if not queue:

                request = {
                    "observation/image":
                        base.policy_image(
                            obs, "agentview"
                        ),

                    "observation/wrist_image":
                        base.policy_image(
                            obs, "robot0_eye_in_hand"
                        ),

                    "observation/state":
                        robot_state(obs),

                    "prompt": prompt,
                }

                start = time.perf_counter()

                response = client.infer(request)

                elapsed = (
                    time.perf_counter() - start
                )

                infer_times.append(elapsed)

                chunk = np.asarray(
                    response["actions"]
                )

                assert chunk.ndim == 2
                assert chunk.shape[1] == 7
                assert len(chunk) >= REPLAN_STEPS
                assert np.isfinite(chunk).all()

                chunks.append({
                    "start_step": step,
                    "actions": chunk.tolist(),
                    "latency_seconds": elapsed,
                })

                queue.extend(
                    chunk[:REPLAN_STEPS]
                )

            action = np.asarray(
                queue.popleft(),
                dtype=np.float32,
            )

            # Follow the original evaluation execution
            # interface without Oracle corrections.
            obs, _, done, _ = env.step(
                action.tolist()
            )

            actions.append(action.tolist())

            state = snapshot(
                env, obs, tracker
            )

            states.append(state)

            if writer is not None:

                writer.append_data(
                    base.raw_image(obs)
                )

            if state["success"]:

                success = True
                reason = "success"
                break

            if done:

                reason = "env_done_without_success"
                break

    finally:

        if writer is not None:
            writer.close()

    return {
        "success": success,
        "reason": reason,
        "num_steps": len(actions),
        "states": states,
        "actions": actions,
        "chunks": chunks,
        "infer_times_seconds": infer_times,
    }


def compute_metrics(trace, prior):

    states = trace["states"]

    bowl = np.asarray([
        s["bowl"] for s in states
    ])

    plate = np.asarray([
        s["plate"] for s in states
    ])

    ramekin = np.asarray([
        s["ramekin"] for s in states
    ])

    eef = np.asarray([
        s["eef"] for s in states
    ])

    goal_dist = np.linalg.norm(
        bowl[:, :2] - plate[:, :2],
        axis=1,
    )

    prior_dist = np.linalg.norm(
        bowl[:, :2] - prior,
        axis=1,
    )

    ramekin_dist = np.linalg.norm(
        bowl[:, :2] - ramekin[:, :2],
        axis=1,
    )

    lift = bowl[:, 2] - bowl[0, 2]

    # Grasp definition:
    # bilateral contact and >= 3.5 cm lift
    # for two consecutive states.
    grasp_step = None
    streak = 0

    for t, s in enumerate(states):

        valid = (
            s["left_contact"]
            and s["right_contact"]
            and lift[t] >= 0.035
        )

        streak = streak + 1 if valid else 0

        if streak >= 2:

            grasp_step = t
            break

    grasp = grasp_step is not None

    gd = float(goal_dist[-1] * 100)
    pd = float(prior_dist[-1] * 100)

    separation = float(
        np.linalg.norm(
            plate[-1, :2] - prior
        ) * 100
    )

    bias = gd - pd

    is_swap = trace["group"] == "swap"

    norm_bias = (
        bias / separation
        if is_swap and separation > 0.001
        else None
    )

    # Actual EEF path length, not commanded motion.
    eef_path = float(
        np.linalg.norm(
            np.diff(eef, axis=0),
            axis=1,
        ).sum() * 100
    )

    # Movement-weighted direction alignment.
    # Only use post-grasp horizontal motion
    # with bilateral contact before and after.
    dots = []
    weights = []

    if grasp:

        for t in range(
            grasp_step, len(states) - 1
        ):

            a = states[t]
            b = states[t + 1]

            if not (
                a["left_contact"]
                and a["right_contact"]
                and b["left_contact"]
                and b["right_contact"]
            ):
                continue

            delta = (
                bowl[t + 1, :2]
                - bowl[t, :2]
            )

            target = (
                plate[t, :2]
                - bowl[t, :2]
            )

            dn = np.linalg.norm(delta)
            tn = np.linalg.norm(target)

            if dn < 0.001 or tn < 0.02:
                continue

            cosine = float(
                np.dot(delta, target)
                / (dn * tn)
            )

            dots.append(
                np.clip(cosine, -1, 1)
            )

            weights.append(dn)

    direction = (
        float(np.average(
            dots, weights=weights
        ))
        if dots else None
    )

    # Mutually exclusive diagnostic categories.
    # These are operational labels, not proven causes.
    if trace["success"]:

        failure = "success"

    elif not grasp:

        failure = "no_confirmed_grasp"

    elif is_swap and pd < 5.0 and gd >= 5.0:

        failure = "historical_region"

    elif gd < 5.0:

        failure = "near_goal_not_success"

    else:

        failure = "other_off_target"

    return {
        "success": trace["success"],

        "steps": trace["num_steps"],

        "steps_to_success": (
            trace["num_steps"]
            if trace["success"] else None
        ),

        "grasp_success": grasp,
        "grasp_step": grasp_step,

        "goal_distance_cm": gd,

        "prior_distance_cm": (
            pd if is_swap else None
        ),

        "ramekin_distance_cm":
            float(ramekin_dist[-1] * 100),

        "spatial_bias_cm": (
            bias if is_swap else None
        ),

        "normalized_bias": norm_bias,

        "historical_region": (
            pd < 5.0 if is_swap else None
        ),

        "max_lift_cm": float(
            np.max(lift) * 100
        ),

        "min_goal_distance_cm": float(
            np.min(goal_dist) * 100
        ),

        "eef_path_cm": eef_path,

        "direction_alignment": direction,

        "plate_displacement_cm": float(
            np.linalg.norm(
                plate[-1] - plate[0]
            ) * 100
        ),

        "final_bilateral_contact": bool(
            states[-1]["left_contact"]
            and states[-1]["right_contact"]
        ),

        "failure_type": failure,

        "mean_inference_ms": (
            float(np.mean(
                trace["infer_times_seconds"]
            ) * 1000)
            if trace["infer_times_seconds"]
            else None
        ),

        "num_inferences": len(trace["chunks"]),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)

    parser.add_argument(
        "--checkpoint-label",
        required=True,
    )

    parser.add_argument(
        "--out",
        required=True,
    )

    parser.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        default=[7, 9],
    )

    parser.add_argument(
        "--episodes",
        nargs="+",
        type=int,
        default=list(range(10, 20)),
    )

    parser.add_argument(
        "--video-episodes",
        nargs="*",
        type=int,
        default=[10],
    )

    args = parser.parse_args()

    assert all(
        10 <= ep <= 19
        for ep in args.episodes
    )

    root = Path(args.out) / args.model

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    prior = historical_positions()

    print(
        "[CONNECT]", args.model,
        flush=True,
    )

    client = (
        base.websocket_client_policy
        .WebsocketClientPolicy(
            "127.0.0.1", 18080
        )
    )

    for group, suite_name in [
        ("standard", "libero_spatial"),
        ("swap", "libero_spatial_swap"),
    ]:

        suite = (
            base.get_benchmark_dict()[
                suite_name
            ]()
        )

        for tid in args.tasks:

            task = suite.get_task(tid)

            init_states = (
                suite.get_task_init_states(tid)
            )

            for ep in args.episodes:

                stem = (
                    f"{group}_task_{tid:02d}"
                    f"_ep_{ep:03d}"
                )

                path = root / (
                    stem + "_trace.json"
                )

                if path.exists():

                    old = json.loads(
                        path.read_text()
                    )

                    assert (
                        old["checkpoint_label"]
                        == args.checkpoint_label
                    )

                    print("[SKIP]", stem)

                    continue

                print(
                    "\n[START]",
                    args.model, stem,
                    flush=True,
                )

                env = base.make_env(task)

                try:

                    obs = base.reset_env(
                        env,
                        init_states[ep],
                    )

                    video = (
                        root / (stem + ".mp4")
                        if ep in args.video_episodes
                        else None
                    )

                    trace = rollout(
                        env,
                        obs,
                        client,
                        task.language,
                        video,
                    )

                finally:

                    env.close()

                trace.update({
                    "model": args.model,
                    "group": group,
                    "task_id": tid,
                    "episode_id": ep,
                    "prompt": task.language,
                    "checkpoint_label":
                        args.checkpoint_label,
                    "prior_xy":
                        prior[tid].tolist(),
                    "max_steps": MAX_STEPS,
                    "replan_steps": REPLAN_STEPS,
                    "env_seed": base.SEED,
                })

                trace["metrics"] = (
                    compute_metrics(
                        trace,
                        prior[tid],
                    )
                )

                # Atomic write to avoid partial JSON files.
                temp = path.with_suffix(".tmp")

                temp.write_text(
                    json.dumps(
                        trace,
                        allow_nan=False,
                    )
                )

                temp.replace(path)

                m = trace["metrics"]

                print(
                    "[RESULT]",
                    args.model,
                    stem,
                    "success=", m["success"],
                    "grasp=", m["grasp_success"],
                    "steps=", m["steps"],
                    "goal_cm=", round(
                        m["goal_distance_cm"], 3
                    ),
                    "bias_cm=", m["spatial_bias_cm"],
                    "failure=", m["failure_type"],
                    flush=True,
                )

    print(
        "[COMPLETE]", args.model,
        flush=True,
    )


if __name__ == "__main__":
    main()
