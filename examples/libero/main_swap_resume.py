import argparse
import collections
import csv
import json
import os
from pathlib import Path

import imageio
import numpy as np
from PIL import Image

import libero.libero as libero_core
from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark_dict
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.bddl_utils import robosuite_parse_problem

from openpi_client import image_tools
from openpi_client import websocket_client_policy

# Reuse the quaternion conversion from our existing evaluator.
from main_ood import _quat2axisangle

SEED = 7
MAX_STEPS = 220
WAIT_STEPS = 10
REPLAN_STEPS = 5
DUMMY_ACTION = [0.0] * 6 + [-1.0]

SUITES = {
    "standard": "libero_spatial",
    "swap": "libero_spatial_swap",
}


def get_bddl(task):
    return (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )


def make_env(task):
    env = OffScreenRenderEnv(
        bddl_file_name=str(get_bddl(task)),
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(SEED)
    return env


def reset_env(env, state):
    env.reset()

    state = np.asarray(state)

    expected = np.asarray(
        env.get_sim_state()
    ).size

    assert state.size == expected, (
        f"State mismatch: {state.size} vs {expected}"
    )

    obs = env.set_init_state(state)

    for _ in range(WAIT_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)

    assert not env.check_success(), (
        "Task already successful before policy execution"
    )

    return obs


def raw_image(obs, camera="agentview"):
    return np.ascontiguousarray(
        obs[camera + "_image"][::-1, ::-1]
    )


def policy_image(obs, camera):
    return image_tools.convert_to_uint8(
        image_tools.resize_with_pad(
            raw_image(obs, camera), 224, 224
        )
    )


def scene_info(env, obs):
    positions = {}

    for name, obj in env.env.objects_dict.items():
        idx = env.sim.model.body_name2id(
            obj.root_body
        )
        positions[name] = (
            env.sim.data.body_xpos[idx].tolist()
        )

    for name, obj in env.env.fixtures_dict.items():
        idx = env.sim.model.body_name2id(
            obj.root_body
        )
        positions[name] = (
            env.sim.data.body_xpos[idx].tolist()
        )

    camera_id = env.sim.model.camera_name2id(
        "agentview"
    )

    return {
        "objects": positions,
        "eef": obs["robot0_eef_pos"].tolist(),
        "camera_pos": env.sim.data.cam_xpos[
            camera_id
        ].tolist(),
        "camera_rot": env.sim.data.cam_xmat[
            camera_id
        ].tolist(),
    }


def rollout(env, obs, client, prompt):

    actions = collections.deque()
    frames = []
    success = False

    for step in range(1, MAX_STEPS + 1):

        img = policy_image(obs, "agentview")
        wrist = policy_image(
            obs, "robot0_eye_in_hand"
        )

        frames.append(img)

        if not actions:
            request = {
                "observation/image": img,
                "observation/wrist_image": wrist,
                "observation/state": np.concatenate([
                    obs["robot0_eef_pos"],
                    _quat2axisangle(
                        obs["robot0_eef_quat"].copy()
                    ),
                    obs["robot0_gripper_qpos"],
                ]),
                "prompt": prompt,
            }

            chunk = np.asarray(
                client.infer(request)["actions"]
            )

            assert len(chunk) >= REPLAN_STEPS
            assert np.isfinite(chunk).all()

            actions.extend(chunk[:REPLAN_STEPS])

        action = actions.popleft()

        obs, _, done, _ = env.step(action.tolist())

        if done:
            success = True
            break

    return success, step, frames, obs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["preflight", "eval"],
        required=True,
    )
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    assert args.tasks > 0
    assert args.limit > 0

    np.random.seed(SEED)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    assert str(libero_core.__file__).startswith(
        os.environ["PRO_ROOT"] + "/"
    ), "Wrong LIBERO package imported"

    bench = get_benchmark_dict()

    suites = {
        key: bench[value]()
        for key, value in SUITES.items()
    }

    maps = {
        key: {
            suite.get_task(i).name: i
            for i in range(suite.n_tasks)
        }
        for key, suite in suites.items()
    }

    assert set(maps["standard"]) == set(maps["swap"])

    names = list(maps["standard"])[:args.tasks]

    client = None

    if args.mode == "eval":
        client = websocket_client_policy.WebsocketClientPolicy(
            "127.0.0.1", 18080
        )

    manifest = []
    scene_path = out / "scene_states.json"

    scene_records = (
        json.loads(scene_path.read_text())
        if scene_path.exists()
        else []
    )

    csv_path = out / "episode_results.csv"

    assert args.mode == "eval"

    completed = {}

    if csv_path.exists() and csv_path.stat().st_size:

        with csv_path.open("r", newline="") as old_f:

            for row in csv.DictReader(old_f):

                key = (
                    row["group"],
                    row["task_name"],
                    int(row["episode_id"]),
                )

                assert key not in completed
                assert row["success"] in ("0", "1")
                assert 1 <= int(row["steps"]) <= MAX_STEPS

                completed[key] = row

    print("[RESUME] Existing completed episodes:",
          len(completed))

    need_header = (
        not csv_path.exists()
        or csv_path.stat().st_size == 0
    )

    with csv_path.open("a", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group", "task_id", "task_name",
                "episode_id", "success", "steps",
                "prompt",
            ],
        )
        if need_header:
            writer.writeheader()
            f.flush()

        for name in names:

            tasks = {}
            states = {}
            definitions = {}

            for group in SUITES:

                idx = maps[group][name]
                suite = suites[group]

                tasks[group] = suite.get_task(idx)
                states[group] = (
                    suite.get_task_init_states(idx)
                )

                definitions[group] = robosuite_parse_problem(
                    str(get_bddl(tasks[group]))
                )

            standard_def = definitions["standard"]
            swap_def = definitions["swap"]

            language_same = (
                standard_def["language_instruction"]
                == swap_def["language_instruction"]
            )

            goal_same = (
                standard_def["goal_state"]
                == swap_def["goal_state"]
            )

            n = min(
                args.limit,
                len(states["standard"]),
                len(states["swap"]),
            )

            assert n > 0

            print("\n===== TASK =====", name)
            print("Standard states:", len(states["standard"]))
            print("Swap states:", len(states["swap"]))
            print("Language unchanged:", language_same)
            print("Goal unchanged:", goal_same)
            print("Planned trials per group:", n)

            if not language_same:
                print("WARNING: BDDL language changed")
                print("Standard:", standard_def["language_instruction"])
                print("Swap:", swap_def["language_instruction"])

            if not goal_same:
                print("WARNING: BDDL goal changed")
                print("Standard:", standard_def["goal_state"])
                print("Swap:", swap_def["goal_state"])

            manifest.append({
                "name": name,
                "standard_states": len(states["standard"]),
                "swap_states": len(states["swap"]),
                "trials_per_group": n,
                "language_same": language_same,
                "goal_same": goal_same,
            })

            for group in SUITES:

                task = tasks[group]
                tid = maps[group][name]

                # Preserve the original filename-based prompt
                # when both BDDL language fields agree.
                prompt = task.language

                # If the language actually changed, use the
                # BDDL instruction instead of a stale filename.
                if not language_same:
                    prompt = " ".join(
                        definitions[group]["language_instruction"]
                    )

                env = make_env(task)

                try:
                    count = 1 if args.mode == "preflight" else n

                    for ep in range(count):

                        resume_key = (group, name, ep)

                        if resume_key in completed:

                            old = completed[resume_key]

                            assert int(old["task_id"]) == tid
                            assert old["prompt"] == prompt

                            suffix = (
                                "success"
                                if old["success"] == "1"
                                else "failure"
                            )

                            video = out / (
                                f"{group}_task_{tid:02d}"
                                f"_episode_{ep:03d}"
                                f"_{suffix}.mp4"
                            )

                            assert video.is_file(), (
                                f"Missing video: {video}"
                            )

                            assert video.stat().st_size > 0

                            print(
                                "[RESUME_SKIP]",
                                f"group={group}",
                                f"task_id={tid}",
                                f"episode={ep}",
                            )

                            continue

                        obs = reset_env(
                            env, states[group][ep]
                        )

                        stem = (
                            f"{group}_task_{tid:02d}"
                            f"_episode_{ep:03d}"
                        )

                        Image.fromarray(
                            raw_image(obs)
                        ).save(out / f"{stem}_initial.png")

                        info = scene_info(env, obs)

                        scene_records.append({
                            "group": group,
                            "task_id": tid,
                            "task_name": name,
                            "episode_id": ep,
                            "prompt": prompt,
                            **info,
                        })

                        print("[SCENE]", group, tid, ep)
                        print("  prompt:", prompt)
                        print("  bowl:", info["objects"].get(
                            "akita_black_bowl_1"
                        ))
                        print("  plate:", info["objects"].get(
                            "plate_1"
                        ))

                        if args.mode == "preflight":
                            continue

                        success, steps, frames, obs = rollout(
                            env, obs, client, prompt
                        )

                        suffix = (
                            "success" if success else "failure"
                        )

                        imageio.mimwrite(
                            str(out / f"{stem}_{suffix}.mp4"),
                            frames,
                            fps=10,
                        )

                        Image.fromarray(
                            raw_image(obs)
                        ).save(out / f"{stem}_final.png")

                        writer.writerow({
                            "group": group,
                            "task_id": tid,
                            "task_name": name,
                            "episode_id": ep,
                            "success": int(success),
                            "steps": steps,
                            "prompt": prompt,
                        })

                        f.flush()

                        tmp_scene = out / "scene_states.tmp"

                        tmp_scene.write_text(
                            json.dumps(scene_records, indent=2)
                        )

                        tmp_scene.replace(scene_path)

                        print(
                            "[SWAP_RESULT]",
                            f"group={group}",
                            f"task_id={tid}",
                            f"episode={ep}",
                            f"success={success}",
                            f"steps={steps}",
                        )

                finally:
                    env.close()

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    (out / "scene_states.json").write_text(
        json.dumps(scene_records, indent=2)
    )

    print("\n===== COMPLETE =====")
    print("Tasks:", len(names))
    print(
        "Planned trials per group:",
        sum(x["trials_per_group"] for x in manifest)
    )
    print("Saved:", out)


if __name__ == "__main__":
    main()
