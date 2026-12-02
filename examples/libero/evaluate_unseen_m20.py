import argparse
import json
from pathlib import Path

import imageio
import numpy as np

import evaluate_m20 as ev

base = ev.base

ROOT = Path("data/libero/evaluation/m20_unseen_v1")
PLAN = ROOT / "unseen_plan.json"

TASKS = [7, 9]
EPISODES = list(range(20, 25))
MIN_DISTANCE = 0.08

# Fixed candidate order, independent of policy outcomes.
CANDIDATES = [
    (-0.07, 0.20),
    (-0.07, 0.30),
    (-0.07, 0.10),
    (-0.30, 0.20),
    (-0.30, 0.30),
    (-0.30, 0.10),
    (0.17, 0.20),
    (0.17, 0.30),
    (0.17, 0.10),
    (-0.07, 0.05),
    (-0.30, 0.05),
    (0.17, 0.05),
    (0.00, 0.32),
    (-0.16, 0.32),
    (0.10, 0.32),
]


def training_positions():
    manifest = Path(
        "data/lora/oracle_approved_manifest.json"
    )

    positions = []

    for r in json.loads(manifest.read_text()):

        assert 0 <= r["episode_id"] <= 9

        with np.load(r["file"]) as d:
            scene = json.loads(
                str(d["initial_scene"].item())
            )

        positions.append(
            scene["objects"][ev.PLATE][:2]
        )

    return np.asarray(positions)


def suite():
    return base.get_benchmark_dict()[
        "libero_spatial_swap"
    ]()


def plate_contacts(env):

    obj = env.env.objects_dict[ev.PLATE]
    sim = env.sim

    ids = {
        sim.model.geom_name2id(name)
        for name in obj.contact_geoms
    }

    names = []

    for i in range(sim.data.ncon):

        c = sim.data.contact[i]
        a, b = int(c.geom1), int(c.geom2)

        if a in ids and b not in ids:
            other = b

        elif b in ids and a not in ids:
            other = a

        else:
            continue

        geom = sim.model.geom_id2name(other)

        body = sim.model.body_id2name(
            int(sim.model.geom_bodyid[other])
        )

        names.append(f"{geom}/{body}")

    return names


def in_camera(env):

    sim = env.sim
    cid = sim.model.camera_name2id("agentview")

    camera = sim.data.cam_xpos[cid]
    rotation = sim.data.cam_xmat[cid].reshape(3, 3)

    pos = ev.object_pos(env, ev.PLATE)

    local = rotation.T @ (pos - camera)

    depth = -local[2]

    if depth <= 0:
        return False

    fovy = np.deg2rad(sim.model.cam_fovy[cid])
    half = depth * np.tan(fovy / 2)

    return bool(
        abs(local[0]) < 0.85 * half
        and abs(local[1]) < 0.85 * half
    )


def relocate(env, obs, xy):

    initial = base.scene_info(env, obs)["objects"]

    old = ev.object_pos(env, ev.PLATE)

    obj = env.env.objects_dict[ev.PLATE]

    assert len(obj.joints) == 1

    joint = obj.joints[0]

    qpos = np.asarray(
        env.sim.data.get_joint_qpos(joint)
    ).copy()

    assert qpos.shape == (7,)

    old_quat = qpos[3:].copy()

    # Change only the plate's XY translation.
    qpos[:2] += np.asarray(xy) - old[:2]

    env.sim.data.set_joint_qpos(joint, qpos)
    env.sim.data.set_joint_qvel(joint, np.zeros(6))

    env.sim.forward()

    obs = env.regenerate_obs_from_state(
        env.get_sim_state()
    )

    positions = []
    contacts = []

    # Extra settling steps after relocation.
    for _ in range(10):

        obs, _, _, _ = env.step(base.DUMMY_ACTION)

        positions.append(
            ev.object_pos(env, ev.PLATE)
        )

        names = plate_contacts(env)

        assert all(
            "table" in n.lower() for n in names
        ), ("unexpected_contact", names)

        contacts.append(names)

    new = positions[-1]

    assert np.linalg.norm(
        new[:2] - np.asarray(xy)
    ) < 0.005, "plate_xy_drift"

    assert abs(new[2] - old[2]) < 0.005, (
        "plate_height_changed", old, new
    )

    assert np.max(
        np.linalg.norm(
            np.asarray(positions[-4:]) - new,
            axis=1,
        )
    ) < 0.002, "plate_unstable"

    assert any(contacts[-4:]), "no_table_support"

    new_quat = np.asarray(
        env.sim.data.get_joint_qpos(joint)
    )[3:]

    assert abs(
        np.dot(old_quat, new_quat)
    ) > 0.999, "plate_orientation_changed"

    final = base.scene_info(env, obs)["objects"]

    for name, pos in initial.items():

        if name == ev.PLATE:
            continue

        movement = np.linalg.norm(
            np.asarray(final[name]) - np.asarray(pos)
        )

        assert movement < 0.01, (
            "other_object_moved", name, movement
        )

    assert in_camera(env), "plate_outside_camera"
    assert not env.check_success()

    return obs


def preflight():

    ROOT.mkdir(parents=True, exist_ok=True)

    assert not PLAN.exists(), (
        "Plan already exists:", PLAN
    )

    train = training_positions()
    benchmark = suite()

    selected = []
    cases = []

    for xy in CANDIDATES:

        distance = float(
            np.min(
                np.linalg.norm(
                    train - np.asarray(xy), axis=1
                )
            )
        )

        if distance < MIN_DISTANCE:

            print("[REJECT TRAIN DISTANCE]", xy, distance)
            continue

        if any(
            np.linalg.norm(
                np.asarray(xy) - np.asarray(p)
            ) < MIN_DISTANCE
            for p in selected
        ):
            continue

        valid = True
        pending = []

        for tid in TASKS:

            task = benchmark.get_task(tid)
            states = benchmark.get_task_init_states(tid)

            for ep in EPISODES:

                env = base.make_env(task)

                try:

                    obs = base.reset_env(
                        env, states[ep]
                    )

                    obs = relocate(env, obs, xy)

                    plate = ev.object_pos(
                        env, ev.PLATE
                    )

                    actual_distance = float(
                        np.min(
                            np.linalg.norm(
                                train - plate[:2],
                                axis=1,
                            )
                        )
                    )

                    assert actual_distance >= MIN_DISTANCE

                    case = {
                        "position_id": len(selected) + 1,
                        "task_id": tid,
                        "episode_id": ep,
                        "target_xy": list(xy),
                        "min_train_distance_cm":
                            actual_distance * 100,
                        "objects":
                            base.scene_info(
                                env, obs
                            )["objects"],
                        "robot_state":
                            ev.robot_state(obs).tolist(),
                    }

                    pending.append((
                        case,
                        base.raw_image(obs).copy(),
                    ))

                except AssertionError as exc:

                    valid = False

                    print(
                        "[REJECT]",
                        xy, tid, ep, str(exc),
                        flush=True,
                    )

                finally:
                    env.close()

                if not valid:
                    break

            if not valid:
                break

        if not valid:
            continue

        selected.append(list(xy))

        folder = ROOT / "preflight_images"
        folder.mkdir(exist_ok=True)

        for case, image in pending:

            stem = (
                f"p{case['position_id']:02d}"
                f"_task_{case['task_id']:02d}"
                f"_ep_{case['episode_id']:03d}"
            )

            imageio.imwrite(
                folder / (stem + ".png"),
                image,
            )

            cases.append(case)

        print(
            "[ACCEPT]",
            "Position", len(selected),
            "XY", xy,
            flush=True,
        )

        if len(selected) == 3:
            break

    assert len(selected) == 3, (
        "Insufficient valid positions", selected
    )

    assert len(cases) == 30

    PLAN.write_text(
        json.dumps({
            "positions": selected,
            "cases": cases,
            "source_layout": "swap",
            "min_train_distance_m": MIN_DISTANCE,
            "extra_settle_steps": 10,
        }, indent=2)
    )

    print("[PASS] Three unseen positions:", selected)
    print("[PASS] Cases per model:", len(cases))
    print("[SAVED]", PLAN)


def evaluate(args):

    plan = json.loads(PLAN.read_text())
    benchmark = suite()

    assert len(plan["cases"]) == 30

    root = Path(args.out) / args.model
    root.mkdir(parents=True, exist_ok=True)

    prior = ev.historical_positions()

    client = (
        base.websocket_client_policy
        .WebsocketClientPolicy("127.0.0.1", 18080)
    )

    for case in plan["cases"]:

        tid = case["task_id"]
        ep = case["episode_id"]
        pid = case["position_id"]

        stem = (
            f"unseen_p{pid:02d}"
            f"_task_{tid:02d}"
            f"_ep_{ep:03d}"
        )

        path = root / (stem + "_trace.json")

        if path.exists():

            previous = json.loads(path.read_text())

            assert (
                previous["checkpoint_label"]
                == args.checkpoint_label
            )

            assert previous["target_xy"] == case["target_xy"]

            print("[SKIP]", stem)
            continue

        task = benchmark.get_task(tid)
        states = benchmark.get_task_init_states(tid)

        env = base.make_env(task)

        try:

            obs = base.reset_env(env, states[ep])

            obs = relocate(
                env, obs, case["target_xy"]
            )

            current = base.scene_info(
                env, obs
            )["objects"]

            # Verify the same scene across all policies.
            for name, pos in case["objects"].items():

                error = np.linalg.norm(
                    np.asarray(current[name])
                    - np.asarray(pos)
                )

                assert error < 0.005, (
                    "scene_mismatch", stem, name, error
                )

            assert np.max(
                np.abs(
                    ev.robot_state(obs)
                    - np.asarray(case["robot_state"])
                )
            ) < 0.005, "robot_state_mismatch"

            video = (
                root / (stem + ".mp4")
                if ep == 20 else None
            )

            print("[START]", args.model, stem, flush=True)

            trace = ev.rollout(
                env, obs, client, task.language, video
            )

        finally:
            env.close()

        trace.update({
            **case,
            "model": args.model,
            "group": "unseen",
            "checkpoint_label": args.checkpoint_label,
            "prompt": task.language,
            "prior_xy": prior[tid].tolist(),
            "max_steps": ev.MAX_STEPS,
            "replan_steps": ev.REPLAN_STEPS,
            "env_seed": base.SEED,
        })

        trace["metrics"] = ev.compute_metrics(
            trace, prior[tid]
        )

        temp = path.with_suffix(".tmp")

        temp.write_text(
            json.dumps(trace, allow_nan=False)
        )

        temp.replace(path)

        m = trace["metrics"]

        print(
            "[RESULT]", args.model, stem,
            "success=", m["success"],
            "grasp=", m["grasp_success"],
            "goal_cm=", round(m["goal_distance_cm"], 2),
            "steps=", m["steps"],
            flush=True,
        )

    print("[COMPLETE]", args.model)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight", action="store_true"
    )

    parser.add_argument("--model")
    parser.add_argument("--checkpoint-label")
    parser.add_argument("--out", default=str(ROOT))

    args = parser.parse_args()

    if args.preflight:
        preflight()

    else:
        assert args.model
        assert args.checkpoint_label
        evaluate(args)
