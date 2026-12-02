import argparse
import collections
import json
import os
from pathlib import Path

import imageio
import numpy as np
from PIL import Image

import main_swap as base

TRACKED = [
    "akita_black_bowl_1",
    "akita_black_bowl_2",
    "plate_1",
    "glazed_rim_porcelain_ramekin_1",
]


def snapshot(env, obs):

    sim = env.sim
    model = sim.model
    data = sim.data

    scene = base.scene_info(env, obs)

    objects = {
        name: scene["objects"][name]
        for name in TRACKED
        if name in scene["objects"]
    }

    assert all(name in objects for name in TRACKED)

    contacts = []

    for i in range(data.ncon):

        c = data.contact[i]

        g1 = int(c.geom1)
        g2 = int(c.geom2)

        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        contacts.append({
            "geom1": g1,
            "geom2": g2,
            "body1": str(model.body_names[b1]),
            "body2": str(model.body_names[b2]),
            "distance": float(c.dist),
        })

    return {
        "eef": np.asarray(
            obs["robot0_eef_pos"]
        ).tolist(),

        "eef_quat": np.asarray(
            obs["robot0_eef_quat"]
        ).tolist(),

        "gripper_qpos": np.asarray(
            obs["robot0_gripper_qpos"]
        ).tolist(),

        "objects": objects,

        "contacts": contacts,
    }


def rollout_trace(env, obs, client, prompt):

    actions = collections.deque()

    frames = []
    chunks = []
    steps = []

    success = False
    chunk_id = -1

    for step in range(1, base.MAX_STEPS + 1):

        img = base.policy_image(obs, "agentview")

        wrist = base.policy_image(
            obs, "robot0_eye_in_hand"
        )

        frames.append(img)

        before = snapshot(env, obs)

        if not actions:

            request = {
                "observation/image": img,
                "observation/wrist_image": wrist,

                "observation/state": np.concatenate([
                    obs["robot0_eef_pos"],
                    base._quat2axisangle(
                        obs["robot0_eef_quat"].copy()
                    ),
                    obs["robot0_gripper_qpos"],
                ]),

                "prompt": prompt,
            }

            response = client.infer(request)

            chunk = np.asarray(response["actions"])

            assert chunk.ndim == 2
            assert chunk.shape[1] == 7
            assert len(chunk) >= base.REPLAN_STEPS
            assert np.isfinite(chunk).all()

            chunk_id += 1

            chunks.append({
                "chunk_id": chunk_id,
                "start_step": step,
                "shape": list(chunk.shape),
                "predicted_actions": chunk.tolist(),
                "input_state": request[
                    "observation/state"
                ].tolist(),
            })

            actions.extend(
                chunk[:base.REPLAN_STEPS]
            )

        action = actions.popleft()

        chunk_offset = (
            step - chunks[-1]["start_step"]
        )

        obs, _, done, _ = env.step(
            action.tolist()
        )

        after = snapshot(env, obs)

        steps.append({
            "step": step,
            "chunk_id": chunk_id,
            "chunk_offset": chunk_offset,
            "executed_action": action.tolist(),
            "before": before,
            "after": after,
            "success": bool(done),
        })

        if done:
            success = True
            break

    return {
        "success": success,
        "num_steps": len(steps),
        "num_chunks": len(chunks),
        "chunks": chunks,
        "steps": steps,
    }, frames, obs


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tasks", nargs="+", type=int,
        default=[7, 9]
    )

    parser.add_argument(
        "--episodes", nargs="+", type=int,
        default=[0, 1, 2]
    )

    parser.add_argument(
        "--out", required=True
    )

    args = parser.parse_args()

    np.random.seed(base.SEED)

    assert str(base.libero_core.__file__).startswith(
        os.environ["PRO_ROOT"] + "/"
    ), "Wrong LIBERO package"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bench = base.get_benchmark_dict()

    suites = {
        group: bench[name]()
        for group, name in base.SUITES.items()
    }

    client = (
        base.websocket_client_policy.WebsocketClientPolicy(
            "127.0.0.1", 18080
        )
    )

    for tid in args.tasks:

        std_task = suites["standard"].get_task(tid)
        swap_task = suites["swap"].get_task(tid)

        assert std_task.name == swap_task.name

        for group, suite in suites.items():

            task = suite.get_task(tid)
            states = suite.get_task_init_states(tid)

            prompt = task.language

            env = base.make_env(task)

            try:
                for ep in args.episodes:

                    assert 0 <= ep < len(states)

                    stem = (
                        f"{group}_task_{tid:02d}"
                        f"_episode_{ep:03d}"
                    )

                    trace_path = out / f"{stem}_trace.json"

                    if trace_path.exists():
                        print("[SKIP]", stem)
                        continue

                    obs = base.reset_env(
                        env, states[ep]
                    )

                    initial = snapshot(env, obs)

                    Image.fromarray(
                        base.raw_image(obs)
                    ).save(
                        out / f"{stem}_initial.png"
                    )

                    print("\n[TRACE_START]", stem)
                    print("Prompt:", prompt)

                    result, frames, obs = rollout_trace(
                        env, obs, client, prompt
                    )

                    result.update({
                        "group": group,
                        "task_id": tid,
                        "task_name": task.name,
                        "episode_id": ep,
                        "prompt": prompt,
                        "seed": base.SEED,
                        "replan_steps": base.REPLAN_STEPS,
                        "max_steps": base.MAX_STEPS,
                        "initial": initial,
                        "final": snapshot(env, obs),
                    })

                    suffix = (
                        "success" if result["success"]
                        else "failure"
                    )

                    imageio.mimwrite(
                        str(out / f"{stem}_{suffix}.mp4"),
                        frames,
                        fps=10,
                    )

                    Image.fromarray(
                        base.raw_image(obs)
                    ).save(
                        out / f"{stem}_final.png"
                    )

                    tmp = trace_path.with_suffix(".tmp")

                    tmp.write_text(
                        json.dumps(result)
                    )

                    tmp.replace(trace_path)

                    print(
                        "[TRACE_RESULT]",
                        stem,
                        f"success={result['success']}",
                        f"steps={result['num_steps']}",
                        f"chunks={result['num_chunks']}",
                    )

            finally:
                env.close()

    print("\n===== TRACE COMPLETE =====")
    print("Saved:", out)


if __name__ == "__main__":
    main()
