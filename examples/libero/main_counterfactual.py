import argparse
import json
import os
from pathlib import Path

import imageio
import numpy as np
from PIL import Image

import main_swap as base
import main_swap_trace as trace

RAMEKIN = "glazed_rim_porcelain_ramekin_1"
BOWL = "akita_black_bowl_1"
PLATE = "plate_1"

GROUPS = ["swap_control", "empty_prior"]


def xy_dist(a, b):
    return float(np.linalg.norm(
        np.asarray(a)[:2] - np.asarray(b)[:2]
    ))


def get_free_joint(env):
    obj = env.env.objects_dict[RAMEKIN]

    for joint in obj.joints:
        q = np.asarray(
            env.sim.data.get_joint_qpos(joint)
        )

        if q.shape == (7,):
            return joint

    raise RuntimeError("Ramekin free joint not found")


def object_bodies(env):
    model = env.sim.model

    root = model.body_name2id(
        env.env.objects_dict[RAMEKIN].root_body
    )

    ids = {root}

    for i in range(model.nbody):
        j = i

        while j > 0:
            if j == root:
                ids.add(i)
                break

            j = int(model.body_parentid[j])

    return ids


def external_contacts(env, body_ids):
    sim = env.sim
    contacts = {}

    for i in range(sim.data.ncon):
        c = sim.data.contact[i]

        g1, g2 = int(c.geom1), int(c.geom2)

        b1 = int(sim.model.geom_bodyid[g1])
        b2 = int(sim.model.geom_bodyid[g2])

        if b1 in body_ids and b2 not in body_ids:
            other = g2

        elif b2 in body_ids and b1 not in body_ids:
            other = g1

        else:
            continue

        contacts[other] = min(
            contacts.get(other, float("inf")),
            float(c.dist),
        )

    return contacts


def relocate_ramekin(env, obs, fixed_xy=None):
    sim = env.sim

    joint = get_free_joint(env)

    q0 = sim.data.get_joint_qpos(joint).copy()

    positions = base.scene_info(env, obs)["objects"]

    origin = np.asarray(positions[RAMEKIN])

    others = {
        name: np.asarray(pos)
        for name, pos in positions.items()
        if name != RAMEKIN
    }

    body_ids = object_bodies(env)

    sim.forward()

    original_contacts = external_contacts(
        env, body_ids
    )

    assert original_contacts, (
        "No initial support contact for ramekin"
    )

    support_ids = {
        gid for gid in original_contacts
        if "table" in str(
            sim.model.geom_id2name(gid)
        ).lower()
        or "table" in str(
            sim.model.body_names[
                int(sim.model.geom_bodyid[gid])
            ]
        ).lower()
    }

    assert support_ids, (
        "Could not identify tabletop contact: "
        + str([
            sim.model.geom_id2name(gid)
            for gid in original_contacts
        ])
    )

    print("[SUPPORT]", [
        sim.model.geom_id2name(gid)
        for gid in support_ids
    ])

    if fixed_xy is not None:

        candidates = [np.asarray(fixed_xy)]

    else:

        candidates = [
            np.array([x, y])
            for x in np.linspace(-0.30, 0.30, 13)
            for y in np.linspace(-0.40, 0.40, 17)
        ]

        def clearance(xy):
            return min(
                xy_dist(xy, p)
                for p in others.values()
            )

        candidates.sort(
            key=clearance,
            reverse=True,
        )

    for xy in candidates:

        if xy_dist(xy, origin) < 0.23:
            continue

        if any(
            xy_dist(xy, p) < 0.16
            for p in others.values()
        ):
            continue

        q = q0.copy()

        # Translate only in the tabletop plane.
        q[:2] += xy - origin[:2]

        sim.data.set_joint_qpos(joint, q)

        sim.forward()

        contacts = external_contacts(
            env, body_ids
        )

        # Must retain tabletop support.
        if not set(contacts) & support_ids:
            continue

        # Reject contacts with other objects or robot.
        if set(contacts) - support_ids:
            continue

        # Reject excessive penetration.
        max_penetration = max(
            0.003,
            max(-v for v in original_contacts.values())
            + 0.001,
        )

        if min(contacts.values()) < -max_penetration:
            continue

        print("[RELOCATION] from:", origin.tolist())
        print("[RELOCATION] to XY:", xy.tolist())

        return xy.tolist()

    sim.data.set_joint_qpos(joint, q0)
    sim.forward()

    raise RuntimeError(
        "No valid ramekin relocation found"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["preflight", "eval"],
        required=True,
    )

    parser.add_argument(
        "--tasks", nargs="+", type=int,
        default=[7, 9],
    )

    parser.add_argument(
        "--episodes", nargs="+", type=int,
        default=[0, 1, 2],
    )

    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    assert str(base.libero_core.__file__).startswith(
        os.environ["PRO_ROOT"] + "/"
    ), "Wrong LIBERO package"

    bench = base.get_benchmark_dict()
    suite = bench["libero_spatial_swap"]()

    client = None

    if args.mode == "eval":
        client = (
            base.websocket_client_policy
            .WebsocketClientPolicy(
                "127.0.0.1", 18080
            )
        )

    for tid in args.tasks:

        task = suite.get_task(tid)
        states = suite.get_task_init_states(tid)

        for ep in args.episodes:

            assert 0 <= ep < len(states)

            case = f"task_{tid:02d}_episode_{ep:03d}"

            plan_path = out / f"{case}_plan.json"

            fixed_xy = None

            if args.mode == "eval":
                assert plan_path.is_file(), (
                    "Run preflight first: " + case
                )

                plan = json.loads(
                    plan_path.read_text()
                )

                fixed_xy = plan["new_ramekin_xy"]

            baseline = None
            relocated_xy = None

            for group in GROUPS:

                np.random.seed(base.SEED)

                env = base.make_env(task)

                try:
                    obs = base.reset_env(
                        env, states[ep]
                    )

                    env.sim.forward()

                    sim = env.sim
                    joint = get_free_joint(env)

                    start, end = (
                        sim.model.get_joint_qpos_addr(
                            joint
                        )
                    )

                    assert end - start == 7

                    before = trace.snapshot(env, obs)

                    qpos0 = sim.data.qpos.copy()
                    qvel0 = sim.data.qvel.copy()

                    if group == "swap_control":

                        baseline = {
                            "qpos": qpos0.copy(),
                            "qvel": qvel0.copy(),
                            "snapshot": before,
                        }

                    else:

                        # Verify both groups start
                        # from the same physics state.
                        np.testing.assert_allclose(
                            qpos0,
                            baseline["qpos"],
                            atol=1e-8, rtol=0,
                        )

                        np.testing.assert_allclose(
                            qvel0,
                            baseline["qvel"],
                            atol=1e-8, rtol=0,
                        )

                        relocated_xy = relocate_ramekin(
                            env, obs, fixed_xy
                        )

                    # Refresh both groups in the
                    # same way, without advancing time.
                    obs = env.regenerate_obs_from_state(
                        env.get_sim_state()
                    )

                    after = trace.snapshot(env, obs)

                    expected_qpos = qpos0.copy()

                    if group == "empty_prior":
                        expected_qpos[start:start+2] += (
                            np.asarray(relocated_xy)
                            - np.asarray(
                                before["objects"][RAMEKIN]
                            )[:2]
                        )

                    np.testing.assert_allclose(
                        sim.data.qpos,
                        expected_qpos,
                        atol=1e-8, rtol=0,
                    )

                    np.testing.assert_allclose(
                        sim.data.qvel,
                        qvel0,
                        atol=1e-8, rtol=0,
                    )

                    for name in before["objects"]:
                        if name == RAMEKIN:
                            continue

                        np.testing.assert_allclose(
                            before["objects"][name],
                            after["objects"][name],
                            atol=1e-8, rtol=0,
                        )

                    np.testing.assert_allclose(
                        before["eef"],
                        after["eef"],
                        atol=1e-8, rtol=0,
                    )

                    assert not env.check_success()

                    stem = f"{group}_{case}"

                    print("\n[SCENE]", stem)

                    print("Bowl:",
                          after["objects"][BOWL])

                    print("Plate:",
                          after["objects"][PLATE])

                    print("Ramekin:",
                          after["objects"][RAMEKIN])

                    print("[STATE_CHECK] PASS")

                    if args.mode == "preflight":

                        for camera in [
                            "agentview",
                            "robot0_eye_in_hand",
                        ]:
                            Image.fromarray(
                                base.raw_image(obs, camera)
                            ).save(
                                out / (
                                    f"{stem}_{camera}.png"
                                )
                            )

                        # Dry-run stability check.
                        # This is NOT part of evaluation.
                        initial_r = np.asarray(
                            after["objects"][RAMEKIN]
                        )

                        for _ in range(10):
                            obs, _, _, _ = env.step(
                                base.DUMMY_ACTION
                            )

                        settled = trace.snapshot(env, obs)

                        drift = float(np.linalg.norm(
                            np.asarray(
                                settled["objects"][RAMEKIN]
                            ) - initial_r
                        ))

                        print(
                            "[STABILITY]",
                            f"ramekin drift={drift*100:.3f} cm"
                        )

                        assert drift < 0.01, (
                            "Ramekin is not stable"
                        )

                        continue

                    trace_path = (
                        out / f"{stem}_trace.json"
                    )

                    if trace_path.exists():
                        print("[SKIP]", stem)
                        continue

                    Image.fromarray(
                        base.raw_image(obs)
                    ).save(
                        out / f"{stem}_initial.png"
                    )

                    result, frames, obs = (
                        trace.rollout_trace(
                            env, obs, client,
                            task.language,
                        )
                    )

                    result.update({
                        "group": group,
                        "task_id": tid,
                        "episode_id": ep,
                        "task_name": task.name,
                        "prompt": task.language,
                        "seed": base.SEED,
                        "initial": after,
                        "final": trace.snapshot(env, obs),
                        "old_region": baseline[
                            "snapshot"
                        ]["objects"][RAMEKIN],
                        "replan_steps": base.REPLAN_STEPS,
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
                    tmp.write_text(json.dumps(result))
                    tmp.replace(trace_path)

                    print(
                        "[CF_RESULT]", stem,
                        f"success={result['success']}",
                        f"steps={result['num_steps']}",
                    )

                finally:
                    env.close()

            if args.mode == "preflight":

                assert relocated_xy is not None

                plan_path.write_text(json.dumps({
                    "task_id": tid,
                    "episode_id": ep,
                    "new_ramekin_xy": relocated_xy,
                    "old_ramekin_xyz": baseline[
                        "snapshot"
                    ]["objects"][RAMEKIN],
                }, indent=2))

                print("[PLAN_SAVED]", plan_path)

    print("\n===== COUNTERFACTUAL COMPLETE =====")
    print("Mode:", args.mode)
    print("Saved:", out)


if __name__ == "__main__":
    main()
