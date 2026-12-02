import argparse
import collections
import json
from pathlib import Path

import imageio
import numpy as np

import main_swap as base

BOWL = "akita_black_bowl_1"
PLATE = "plate_1"


def object_pos(env, name):
    obj = env.env.objects_dict[name]
    bid = env.sim.model.body_name2id(obj.root_body)
    return env.sim.data.body_xpos[bid].copy()


def eef_pos(obs):
    return np.asarray(
        obs["robot0_eef_pos"]
    ).copy()


def robot_state(obs):
    return np.concatenate([
        obs["robot0_eef_pos"],
        base._quat2axisangle(
            obs["robot0_eef_quat"].copy()
        ),
        obs["robot0_gripper_qpos"],
    ]).astype(np.float32)


def geom_ids(env, names):
    return {
        env.sim.model.geom_name2id(name)
        for name in names
    }


def contact_pairs(env):
    pairs = set()

    for i in range(env.sim.data.ncon):
        c = env.sim.data.contact[i]
        pairs.add(
            frozenset([
                int(c.geom1),
                int(c.geom2),
            ])
        )

    return pairs


def touching(pairs, a, b):
    return any(
        bool(pair & a) and bool(pair & b)
        for pair in pairs
    )


def position_action(
    error,
    gripper=1.0,
    gain=0.65,
    max_delta=0.025,
):

    delta = gain * np.asarray(
        error, dtype=np.float64
    )

    norm = np.linalg.norm(delta)

    if norm > max_delta:
        delta *= max_delta / norm

    action = np.zeros(7, dtype=np.float32)

    # OSC_POSE: normalized translation -> +/-0.05 m
    action[:3] = np.clip(
        delta / 0.05, -1.0, 1.0
    )

    # Zero rotation: retain controller orientation goal.
    action[3:6] = 0.0

    action[6] = gripper

    return action


def reference_release_height(default=0.025):

    # Estimate resting bowl-to-plate root-height difference
    # from previously successful standard discovery traces.
    values = []

    root = Path(
        "data/libero/traces/swap_trace_01"
    )

    for p in root.glob("standard_*_trace.json"):

        t = json.loads(p.read_text())

        if not t["success"]:
            continue

        if not 0 <= int(t["episode_id"]) <= 9:
            continue

        objects = t["final"]["objects"]

        values.append(
            objects[BOWL][2] - objects[PLATE][2]
        )

    if not values:
        return default

    # Release slightly above the resting reference.
    return float(
        np.clip(
            np.median(values) + 0.012,
            0.018,
            0.060,
        )
    )


def rollout(env, obs, client, prompt, tid, args):

    robot = env.env.robots[0]
    controller = robot.controller

    assert controller.use_delta
    assert controller.control_dim == 6

    assert np.allclose(
        controller.output_max[:3], 0.05
    )

    assert np.allclose(
        controller.output_min[:3], -0.05
    )

    bowl_obj = env.env.objects_dict[BOWL]
    plate_obj = env.env.objects_dict[PLATE]

    bowl_geoms = geom_ids(
        env, bowl_obj.contact_geoms
    )

    plate_geoms = geom_ids(
        env, plate_obj.contact_geoms
    )

    left_geoms = geom_ids(
        env,
        robot.gripper.important_geoms["left_finger"]
    )

    right_geoms = geom_ids(
        env,
        robot.gripper.important_geoms["right_finger"]
    )

    assert bowl_geoms and plate_geoms
    assert left_geoms and right_geoms

    bowl0 = object_pos(env, BOWL)
    plate0 = object_pos(env, PLATE)

    initial_scene = base.scene_info(env, obs)

    safe_z = (
        bowl0[2] + args.lift_height
        if tid == 9
        else max(bowl0[2] + args.lift_height, 1.09)
    )

    release_height = (
        args.release_height
        if args.release_height is not None
        else reference_release_height()
    )

    print("[CONFIG] safe bowl z:", safe_z)
    print("[CONFIG] release root offset:", release_height)
    print("[INITIAL] bowl:", bowl0)
    print("[INITIAL] plate:", plate0)

    images = []
    wrists = []
    states = []
    actions = []
    phases = []
    records = []

    queue = collections.deque()

    phase = "GRASP"
    phase_start = 0

    grasp_streak = 0
    lost_streak = 0
    stable_streak = 0
    aligned_streak = 0

    grasp_offset = None
    release_anchor = None
    retreat_target = None
    verify_anchor = None
    verify_bowl = None

    reason = "max_steps"
    success = False

    def switch(new_phase):

        nonlocal phase, phase_start

        print(
            "[PHASE]", phase,
            "->", new_phase,
            "at step", len(actions),
            flush=True,
        )

        phase = new_phase
        phase_start = len(actions)

    for step in range(args.max_steps):

        bowl = object_pos(env, BOWL)
        plate = object_pos(env, PLATE)
        eef = eef_pos(obs)

        pairs = contact_pairs(env)

        left = touching(
            pairs, bowl_geoms, left_geoms
        )

        right = touching(
            pairs, bowl_geoms, right_geoms
        )

        on_plate = touching(
            pairs, bowl_geoms, plate_geoms
        )

        goal_error = plate[:2] - bowl[:2]
        goal_distance = np.linalg.norm(goal_error)

        lift = bowl[2] - bowl0[2]

        elapsed = step - phase_start

        # Detect unwanted displacement of the target.
        if np.linalg.norm(plate - plate0) > 0.02:
            reason = "plate_displaced"
            break

        if phase == "GRASP":

            if left and right and lift >= 0.035:
                grasp_streak += 1
            else:
                grasp_streak = 0

            if grasp_streak >= 2:

                grasp_offset = bowl - eef

                queue.clear()

                switch("LIFT")

            elif elapsed >= 140:

                reason = "grasp_timeout"
                break

        # Once holding, monitor both contact and relative pose.
        if phase in [
            "LIFT",
            "TRANSPORT",
            "ALIGN",
            "DESCEND",
        ]:

            offset_error = np.linalg.norm(
                bowl - eef - grasp_offset
            )

            if not (left or right) or offset_error > 0.035:
                lost_streak += 1
            else:
                lost_streak = 0

            if lost_streak >= 6:
                reason = "grasp_lost"
                break

        if phase == "LIFT":

            if bowl[2] >= safe_z - 0.008:
                switch("TRANSPORT")

            elif step - phase_start >= 90:
                reason = "lift_timeout"
                break

        if phase == "TRANSPORT":

            if goal_distance < 0.020:
                switch("ALIGN")

            elif step - phase_start >= 160:
                reason = "transport_timeout"
                break

        if phase == "ALIGN":

            if (
                goal_distance < 0.008
                and abs(bowl[2] - safe_z) < 0.015
            ):
                aligned_streak += 1
            else:
                aligned_streak = 0

            if aligned_streak >= 3:
                switch("DESCEND")

            elif step - phase_start >= 70:
                reason = "alignment_timeout"
                break

        if phase == "DESCEND":

            release_z = plate[2] + release_height

            if (
                goal_distance < 0.015
                and (
                    bowl[2] <= release_z + 0.004
                    or on_plate
                )
            ):

                release_anchor = eef.copy()
                switch("RELEASE")

            elif step - phase_start >= 120:
                reason = "descent_timeout"
                break

        if phase == "RELEASE":

            if step - phase_start >= 12:

                retreat_target = eef.copy()
                retreat_target[2] += 0.07

                switch("RETREAT")

        if phase == "RETREAT":

            if (
                np.linalg.norm(
                    retreat_target - eef
                ) < 0.012
            ):

                verify_anchor = eef.copy()
                verify_bowl = bowl.copy()

                switch("VERIFY")

            elif step - phase_start >= 80:
                reason = "retreat_timeout"
                break

        if phase == "VERIFY":

            stable = (
                bool(env.check_success())
                and not left
                and not right
                and goal_distance < 0.025
                and np.linalg.norm(
                    bowl - verify_bowl
                ) < 0.01
            )

            if stable:
                stable_streak += 1
            else:
                stable_streak = 0
                verify_bowl = bowl.copy()

            if stable_streak >= 10:

                success = True
                reason = "stable_success"

                break

            elif step - phase_start >= 40:

                reason = "placement_not_stable"
                break

        image = base.policy_image(
            obs, "agentview"
        )

        wrist = base.policy_image(
            obs, "robot0_eye_in_hand"
        )

        state = robot_state(obs)

        # ==================================================
        # Action generation
        # ==================================================

        if phase == "GRASP":

            if not queue:

                request = {
                    "observation/image": image,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": prompt,
                }

                chunk = np.asarray(
                    client.infer(request)["actions"]
                )

                assert chunk.ndim == 2
                assert chunk.shape[1] == 7
                assert len(chunk) >= base.REPLAN_STEPS
                assert np.isfinite(chunk).all()

                queue.extend(
                    chunk[:base.REPLAN_STEPS]
                )

            action = np.asarray(
                queue.popleft(),
                dtype=np.float32,
            )

        elif phase == "LIFT":

            action = position_action([
                0.0,
                0.0,
                safe_z - bowl[2],
            ])

        elif phase in ["TRANSPORT", "ALIGN"]:

            action = position_action([
                goal_error[0],
                goal_error[1],
                safe_z - bowl[2],
            ],
                max_delta=(
                    0.045
                    if phase == "TRANSPORT"
                    else 0.012
                ),
            )

        elif phase == "DESCEND":

            release_z = plate[2] + release_height

            action = position_action([
                goal_error[0],
                goal_error[1],
                release_z - bowl[2],
            ],
                gain=0.55,
                max_delta=(
                    0.028
                    if bowl[2] - release_z > 0.06
                    else 0.012
                ),
            )

        elif phase == "RELEASE":

            action = position_action(
                release_anchor - eef,
                gripper=-1.0,
                max_delta=0.008,
            )

        elif phase == "RETREAT":

            action = position_action(
                retreat_target - eef,
                gripper=-1.0,
                max_delta=0.020,
            )

        elif phase == "VERIFY":

            action = position_action(
                verify_anchor - eef,
                gripper=-1.0,
                max_delta=0.008,
            )

        else:
            raise RuntimeError(phase)

        action = np.clip(
            action, -1.0, 1.0
        ).astype(np.float32)

        assert action.shape == (7,)
        assert np.isfinite(action).all()

        # Store observation BEFORE applying the action.
        images.append(image.copy())
        wrists.append(wrist.copy())
        states.append(state.copy())
        actions.append(action.copy())
        phases.append(phase)

        obs, _, done, _ = env.step(
            action.tolist()
        )

        records.append({
            "step": step,
            "phase": phase,
            "action": action.tolist(),
            "bowl_before": bowl.tolist(),
            "bowl_after": object_pos(
                env, BOWL
            ).tolist(),
            "plate_before": plate.tolist(),
            "eef_before": eef.tolist(),
            "eef_after": eef_pos(obs).tolist(),
            "left_contact": bool(left),
            "right_contact": bool(right),
            "plate_contact": bool(on_plate),
            "goal_distance_cm": float(
                goal_distance * 100
            ),
            "lift_cm": float(lift * 100),
            "predicate_after": bool(
                env.check_success()
            ),
        })

        if step % 10 == 0:

            print(
                f"[STEP {step:03d}]",
                phase,
                f"goal={goal_distance*100:.2f}cm",
                f"lift={lift*100:.2f}cm",
                f"contact={int(left)}/{int(right)}",
                f"action={np.round(action, 3)}",
                flush=True,
            )

    final_bowl = object_pos(env, BOWL)
    final_plate = object_pos(env, PLATE)

    final_distance = np.linalg.norm(
        final_bowl[:2] - final_plate[:2]
    )

    diagnostic = {
        "success": success,
        "reason": reason,
        "final_phase": phase,
        "num_steps": len(actions),
        "safe_z": float(safe_z),
        "release_height": release_height,
        "initial_scene": initial_scene,
        "final_scene": base.scene_info(env, obs),
        "final_goal_cm": float(
            final_distance * 100
        ),
        "phase_counts": dict(
            collections.Counter(phases)
        ),
        "records": records,
    }

    data = {
        "image": np.asarray(images),
        "wrist_image": np.asarray(wrists),
        "state": np.asarray(
            states, dtype=np.float32
        ),
        "actions": np.asarray(
            actions, dtype=np.float32
        ),
        "phase": np.asarray(phases),
        "task": np.asarray(prompt),
        "fps": np.asarray(
            int(env.env.control_freq)
        ),
        "initial_scene": np.asarray(
            json.dumps(initial_scene)
        ),
    }

    return success, diagnostic, data, obs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=["standard", "swap"],
        default="swap",
    )

    parser.add_argument(
        "--tasks", nargs="+",
        type=int, default=[9],
    )

    parser.add_argument(
        "--episodes", nargs="+",
        type=int, default=[0],
    )

    parser.add_argument(
        "--attempts", type=int, default=1
    )

    parser.add_argument(
        "--max-steps", type=int, default=360
    )

    parser.add_argument(
        "--lift-height", type=float, default=0.10
    )

    parser.add_argument(
        "--release-height", type=float, default=None
    )

    parser.add_argument(
        "--tag", default="oracle_v2"
    )

    args = parser.parse_args()

    assert all(t in [7, 9] for t in args.tasks)
    assert all(0 <= e <= 9 for e in args.episodes)

    np.random.seed(base.SEED)

    raw = Path("data/lora/oracle_raw")

    diag = Path(
        "data/lora/oracle_diagnostics"
    ) / args.tag

    raw.mkdir(parents=True, exist_ok=True)
    diag.mkdir(parents=True, exist_ok=True)

    suite_name = (
        "libero_spatial"
        if args.group == "standard"
        else "libero_spatial_swap"
    )

    suite = base.get_benchmark_dict()[
        suite_name
    ]()

    print("[CONNECT] Original pi05_libero teacher")

    client = (
        base.websocket_client_policy
        .WebsocketClientPolicy(
            "127.0.0.1", 18080
        )
    )

    for tid in args.tasks:

        task = suite.get_task(tid)
        initial_states = suite.get_task_init_states(tid)

        for ep in args.episodes:

            for attempt in range(args.attempts):

                stem = (
                    f"{args.tag}_{args.group}_task_{tid:02d}"
                    f"_ep_{ep:03d}_run_{attempt:03d}"
                )

                path = raw / f"{stem}.npz"
                report = diag / f"{stem}.json"

                if report.exists() or path.exists():
                    print("[SKIP]", stem)
                    continue

                env = base.make_env(task)

                try:

                    obs = base.reset_env(
                        env, initial_states[ep]
                    )

                    print("\n[START]", stem)
                    print("[PROMPT]", task.language)

                    success, info, data, final_obs = rollout(
                        env, obs, client,
                        task.language, tid, args,
                    )

                    info.update({
                        "task_id": tid,
                        "episode_id": ep,
                        "attempt": attempt,
                        "group": args.group,
                        "teacher": "pi05_plus_oracle_v2",
                    })

                    if success:

                        data.update({
                            "task_id": np.asarray(tid),
                            "episode_id": np.asarray(ep),
                            "group": np.asarray(args.group),
                            "teacher": np.asarray(
                                "pi05_plus_oracle_v2"
                            ),
                        })

                        tmp = path.with_suffix(".tmp")

                        with tmp.open("wb") as f:
                            np.savez_compressed(f, **data)

                        tmp.replace(path)

                        print("[SAVED]", path)

                    else:

                        print(
                            "[REJECTED]",
                            info["reason"]
                        )

                    report.write_text(
                        json.dumps(info, indent=2)
                    )

                    if len(data["image"]):

                        video = list(data["image"])

                        video.append(
                            base.policy_image(
                                final_obs, "agentview"
                            )
                        )

                        imageio.mimsave(
                            str(diag / f"{stem}.mp4"),
                            video,
                            fps=20,
                        )

                    print("[RESULT]", json.dumps({
                        "success": success,
                        "reason": info["reason"],
                        "steps": info["num_steps"],
                        "goal_cm": info["final_goal_cm"],
                        "phase_counts": info["phase_counts"],
                    }))

                finally:

                    env.close()

    print("\n[COMPLETE] Oracle collection")


if __name__ == "__main__":
    main()
