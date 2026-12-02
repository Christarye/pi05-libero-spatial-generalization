import argparse
import collections
import json
from pathlib import Path

import numpy as np

import main_swap as base
import main_counterfactual as cf


def collect_episode(env, obs, client, prompt):

    queue = collections.deque()

    images = []
    wrist_images = []
    states = []
    actions = []

    success = False

    for step in range(base.MAX_STEPS):

        state = np.concatenate([
            obs["robot0_eef_pos"],
            base._quat2axisangle(
                obs["robot0_eef_quat"].copy()
            ),
            obs["robot0_gripper_qpos"],
        ]).astype(np.float32)

        image = base.policy_image(
            obs, "agentview"
        )

        wrist = base.policy_image(
            obs, "robot0_eye_in_hand"
        )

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
            queue.popleft(), dtype=np.float32
        )

        # Store observation BEFORE executing action.
        images.append(image.copy())
        wrist_images.append(wrist.copy())
        states.append(state.copy())
        actions.append(action.copy())

        obs, _, done, _ = env.step(
            action.tolist()
        )

        if done:
            success = bool(env.check_success())
            break

    return success, {
        "image": np.stack(images),
        "wrist_image": np.stack(wrist_images),
        "state": np.stack(states),
        "actions": np.stack(actions),
        "task": np.asarray(prompt),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--group",
        choices=["standard", "swap", "empty_prior"],
        required=True,
    )

    parser.add_argument(
        "--tasks", nargs="+", type=int,
        required=True,
    )

    parser.add_argument(
        "--episodes", nargs="+", type=int,
        required=True,
    )

    parser.add_argument(
        "--attempts", type=int, default=1
    )

    parser.add_argument(
        "--out", default="data/lora/raw"
    )

    args = parser.parse_args()

    # Reserve dev/test initial states.
    assert all(0 <= ep <= 9 for ep in args.episodes)

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    np.random.seed(base.SEED)

    bench = base.get_benchmark_dict()

    suite_name = (
        "libero_spatial"
        if args.group == "standard"
        else "libero_spatial_swap"
    )

    suite = bench[suite_name]()

    print("[CONNECT] Policy server")

    client = (
        base.websocket_client_policy
        .WebsocketClientPolicy(
            "127.0.0.1", 18080
        )
    )

    for tid in args.tasks:

        task = suite.get_task(tid)
        initial_states = suite.get_task_init_states(tid)

        env = base.make_env(task)

        try:

            fps = int(env.env.control_freq)

            for ep in args.episodes:

                for attempt in range(args.attempts):

                    stem = (
                        f"{args.group}_task_{tid:02d}"
                        f"_ep_{ep:03d}_run_{attempt:03d}"
                    )

                    path = root / f"{stem}.npz"

                    if path.exists():
                        print("[SKIP]", stem)
                        continue

                    obs = base.reset_env(
                        env, initial_states[ep]
                    )

                    if args.group == "empty_prior":

                        plan_path = Path(
                            "data/libero/traces/"
                            "counterfactual_01"
                        ) / (
                            f"task_{tid:02d}"
                            f"_episode_{ep:03d}_plan.json"
                        )

                        plan = json.loads(
                            plan_path.read_text()
                        )

                        cf.relocate_ramekin(
                            env, obs,
                            plan["new_ramekin_xy"]
                        )

                        obs = env.regenerate_obs_from_state(
                            env.get_sim_state()
                        )

                    assert not env.check_success()

                    initial_scene = base.scene_info(
                        env, obs
                    )

                    print("[START]", stem, task.language)

                    success, data = collect_episode(
                        env, obs, client,
                        task.language
                    )

                    if success:

                        data.update({
                            "fps": np.asarray(fps),
                            "task_id": np.asarray(tid),
                            "episode_id": np.asarray(ep),
                            "group": np.asarray(args.group),
                            "initial_scene": np.asarray(
                                json.dumps(initial_scene)
                            ),
                            "teacher": np.asarray(
                                "pi05_libero_success_filter"
                            ),
                        })

                        tmp = path.with_suffix(".tmp")

                        with tmp.open("wb") as f:
                            np.savez_compressed(f, **data)

                        tmp.replace(path)

                        print(
                            "[SAVED]", path,
                            "frames=", len(data["actions"])
                        )

                    else:
                        print("[REJECTED]", stem)

        finally:
            env.close()

    print("[COMPLETE]")


if __name__ == "__main__":
    main()
