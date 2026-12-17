"""分析 diagnose 模式生成的 JSONL，重点看未到达车辆的特征与环境问题。

用法：
    python tools/analyze_diagnose.py logs/diag_p1_30.jsonl logs/diag_p5_30.jsonl
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "controllers", "supervisor_manager"))
from distance_field import GoalDistanceField  # noqa: E402

GOAL = np.array([0.0, 0.9])
ARRIVE_RADIUS = 0.18
MAX_STEPS = 1000


def wall_line_hits(p0, p1, walls, samples=161):
    """Which wall rectangles the straight segment p0->p1 passes through."""
    hits = []
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    for k, (wx, wy, yaw, hx, hy) in enumerate(walls):
        c, s = np.cos(yaw), np.sin(yaw)
        hit = False
        for t in np.linspace(0.0, 1.0, samples):
            x, y = p0 + t * (p1 - p0)
            rx, ry = x - wx, y - wy
            lx = c * rx + s * ry
            ly = -s * rx + c * ry
            if abs(lx) <= hx and abs(ly) <= hy:
                hit = True
                break
        if hit:
            hits.append(k)
    return hits


def episode_geometry(rows):
    """Compute geodesic/detour/line-of-sight features for each episode/robot."""
    coarse = GoalDistanceField(size=60, half_extent=1.0, robot_radius=0.038)
    fine = GoalDistanceField(size=120, half_extent=1.0, robot_radius=0.038)
    per_ep = {}
    for r in rows:
        walls = r["walls"]
        coarse.reset(walls, GOAL)
        fine.reset(walls, GOAL)
        spawn = np.asarray(r["spawn"], dtype=float)
        final = np.asarray(r["final_positions"], dtype=float)
        start_geo = coarse.distances(spawn)
        start_geo_fine = fine.distances(spawn)
        final_geo_fine = fine.distances(final)
        start_euclid = np.linalg.norm(spawn - GOAL, axis=1)
        detour = start_geo / np.maximum(start_euclid, 1e-6)
        start_hits = [len(wall_line_hits(spawn[i], GOAL, walls)) for i in range(len(spawn))]
        final_hits = [len(wall_line_hits(final[i], GOAL, walls)) for i in range(len(final))]
        per_ep[r["episode"]] = {
            "fine_spawn_reachable": [bool(fine.reachable(p[0], p[1])) for p in spawn],
            "fine_final_reachable": [bool(fine.reachable(p[0], p[1])) for p in final],
            "fine_goal_free": bool(fine.in_free_cell(GOAL[0], GOAL[1])),
            "start_geo": start_geo,
            "start_geo_fine": start_geo_fine,
            "final_geo_fine": final_geo_fine,
            "start_detour": detour,
            "start_hits": start_hits,
            "final_hits": final_hits,
        }
    return per_ep


def load(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score(rows, max_steps=MAX_STEPS):
    arrived_frac = np.mean([np.mean(r["arrived"]) for r in rows])
    collisions = np.mean([r["collisions"] for r in rows])
    steps = np.mean([r["steps"] for r in rows])
    success = np.mean([r["success"] for r in rows])
    collision_score = arrived_frac * max(0.0, 1.0 - collisions / 5.0)
    sc = 0.4 * arrived_frac + 0.4 * collision_score + 0.2 * max(0.0, 1.0 - steps / max_steps)
    return dict(
        success=success,
        arrived=arrived_frac,
        collisions=collisions,
        steps=steps,
        score=sc,
    )


def failed_car_rows(rows, geom=None):
    out = []
    for r in rows:
        spawn = np.asarray(r["spawn"], dtype=float)
        final = np.asarray(r["final_positions"], dtype=float)
        start_d = np.linalg.norm(spawn - GOAL, axis=1)
        order = np.argsort(-start_d)  # rank 0 = farthest at spawn
        rank = np.empty(len(start_d), dtype=int)
        rank[order] = np.arange(len(start_d))
        n_arrived = int(np.sum(r["arrived"]))
        g = geom.get(r["episode"], {}) if geom else {}
        for i in range(len(final)):
            if r["arrived"][i]:
                continue
            traj = np.asarray(r["trajectories"][i], dtype=float)
            if len(traj) >= 2:
                tail = traj[max(0, len(traj) - 3):]
                tail_disp = float(np.linalg.norm(tail[-1] - tail[0]))
            else:
                tail_disp = 0.0
            out.append(
                {
                    "episode": r["episode"],
                    "robot": i,
                    "n_arrived": n_arrived,
                    "success": r["success"],
                    "final_dist": float(r["distances"][i]),
                    "geo_dist": float(r["geodesic_distances"][i]),
                    "min_dist": float(r["min_dist"][i]),
                    "start_dist": float(start_d[i]),
                    "start_geo": float(g.get("start_geo", [np.nan] * 5)[i]),
                    "start_detour": float(g.get("start_detour", [np.nan] * 5)[i]),
                    "start_line_walls": int(g.get("start_hits", [0] * 5)[i]),
                    "final_line_walls": int(g.get("final_hits", [0] * 5)[i]),
                    "start_rank": int(rank[i]),
                    "ever_arrived": bool(r["ever_arrived"][i]),
                    "arrival_step": int(r["arrival_steps"][i]),
                    "recovery_counts": int(r["recovery_counts"][i]),
                    "stuck_counts": int(r["stuck_counts"][i]),
                    "collision_counts": int(r["collision_counts"][i]),
                    "slot": int(r["slot_assignments"][i]),
                    "final_clearance": float(r["final_wall_clearance"][i]),
                    "nearest_other": float(r["final_nearest_other"][i]),
                    "path_length": float(r["path_lengths"][i]),
                    "spawn_pos": spawn[i].tolist(),
                    "final_pos": final[i].tolist(),
                    "reachable": bool(r["final_reachable"][i]),
                    "free_cell": bool(r["final_free_cell"][i]),
                    "episode_steps": int(r["steps"]),
                    "tail_disp": tail_disp,
                    "trajectory": r["trajectories"][i],
                }
            )
    return out


def pct(x):
    return 100.0 * float(np.mean(x))


def describe_list(values):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return "n=0"
    return (
        f"n={len(v)} mean={v.mean():.3f} median={np.median(v):.3f} "
        f"p10={np.percentile(v, 10):.3f} p90={np.percentile(v, 90):.3f}"
    )


def analyze(name, rows, max_steps=MAX_STEPS):
    print("=" * 88)
    print(f"### {name}: {len(rows)} episodes (max_steps={max_steps})")
    s = score(rows, max_steps)
    print(
        f"success={s['success'] * 100:.1f}% arrived={s['arrived'] * 100:.1f}% "
        f"collisions={s['collisions']:.2f} steps={s['steps']:.1f} score={s['score']:.3f}"
    )
    print("episodes:", [(r["episode"], int(r["success"]), int(np.sum(r["arrived"])), r["steps"]) for r in rows])

    print("\n-- environment sanity --")
    print("spawn_reachable all:", all(all(r["spawn_reachable"]) for r in rows))
    print("spawn_free_cell all:", all(all(r["spawn_free_cell"]) for r in rows))
    bad_spawn = [
        (r["episode"], i)
        for r in rows
        for i in range(5)
        if not (r["spawn_reachable"][i] and r["spawn_free_cell"][i])
    ]
    print("bad spawn cells:", bad_spawn)
    print("goal in free cell? (not stored; walls max y<=0.6)")
    print(
        "failed final cells unreachable:",
        sum(
            1
            for r in rows
            for i in range(5)
            if (not r["arrived"][i]) and (not r["final_reachable"][i])
        ),
        " not in free cell:",
        sum(
            1
            for r in rows
            for i in range(5)
            if (not r["arrived"][i]) and (not r["final_free_cell"][i])
        ),
    )
    print(
        "arrived final cells unreachable:",
        sum(
            1
            for r in rows
            for i in range(5)
            if r["arrived"][i] and (not r["final_reachable"][i])
        ),
    )

    geom = episode_geometry(rows)
    print("\n-- geometry / reachability (fine 120x120 grid, robot_radius inflation) --")
    print(
        "fine goal free all:",
        all(g["fine_goal_free"] for g in geom.values()),
        " fine spawn reachable all:",
        all(all(g["fine_spawn_reachable"]) for g in geom.values()),
        " fine final reachable all:",
        all(all(g["fine_final_reachable"]) for g in geom.values()),
    )
    bad_fine = [
        (ep, i)
        for ep, g in geom.items()
        for i in range(5)
        if not (g["fine_spawn_reachable"][i] and g["fine_final_reachable"][i])
    ]
    print("bad fine-grid cells:", bad_fine)
    print(
        "start detour ratio (all cars):",
        describe_list([v for g in geom.values() for v in g["start_detour"]]),
        " max=",
        round(float(np.nanmax([v for g in geom.values() for v in g["start_detour"]])), 3),
    )
    print(
        "start straight line crosses >=1 wall: %.1f%%  >=2 walls: %.1f%%" % (
            pct([h >= 1 for g in geom.values() for h in g["start_hits"]]),
            pct([h >= 2 for g in geom.values() for h in g["start_hits"]]),
        )
    )
    print(
        "distinct wall-count max on straight start-goal line:",
        max(h for g in geom.values() for h in g["start_hits"]),
    )

    # per episode arrived-count distribution
    print("arrived count distribution:", dict(sorted(Counter(int(np.sum(r["arrived"])) for r in rows).items())))
    weird = [
        (r["episode"], int(np.sum(r["arrived"])), r["success"], r["steps"])
        for r in rows
        if np.sum(r["arrived"]) == 5 and not r["success"]
    ]
    print("all arrived but not success (hold/timeout):", weird)

    fc = failed_car_rows(rows, geom)
    print(f"\n-- failed cars (final dist >= {ARRIVE_RADIUS}): {len(fc)} --")
    if fc:
        print("episodes with failed cars:", sorted(set(x["episode"] for x in fc)))
        print("failed per episode:", dict(sorted(Counter(x["episode"] for x in fc).items())))
        print("robot index counts:", dict(sorted(Counter(x["robot"] for x in fc).items())))
        print("final_dist:", describe_list([x["final_dist"] for x in fc]))
        print("geo_dist:", describe_list([x["geo_dist"] for x in fc]))
        print("min_dist ever:", describe_list([x["min_dist"] for x in fc]))
        print("start_dist:", describe_list([x["start_dist"] for x in fc]))
        print("start_geo:", describe_list([x["start_geo"] for x in fc]))
        print("start_detour (geo/euclid):", describe_list([x["start_detour"] for x in fc]))
        print("  detour>=1.15: %.1f%%  >=1.30: %.1f%%" % (
            pct([x["start_detour"] >= 1.15 for x in fc]),
            pct([x["start_detour"] >= 1.30 for x in fc]),
        ))
        print("start_line_walls (straight line hits):", dict(sorted(Counter(x["start_line_walls"] for x in fc).items())))
        print("  >=1 wall: %.1f%%  >=2 walls: %.1f%%" % (
            pct([x["start_line_walls"] >= 1 for x in fc]),
            pct([x["start_line_walls"] >= 2 for x in fc]),
        ))
        print("final_line_walls (straight line from final to goal hits):", dict(sorted(Counter(x["final_line_walls"] for x in fc).items())))
        print("start_rank (0=farthest at spawn):", dict(sorted(Counter(x["start_rank"] for x in fc).items())))
        print("fraction farthest-at-spawn: %.1f%%" % pct([x["start_rank"] == 0 for x in fc]))
        print("ever_arrived (left goal later):", sum(x["ever_arrived"] for x in fc))
        print("min_dist < 0.18 (reached goal at least once): %d (%.1f%%)" % (
            sum(x["min_dist"] < ARRIVE_RADIUS for x in fc), pct([x["min_dist"] < ARRIVE_RADIUS for x in fc])
        ))
        for th in (0.25, 0.30, 0.50, 0.80, 1.0):
            print(f"  min_dist < {th}: {pct([x['min_dist'] < th for x in fc]):.1f}%")
        print("recovery_counts:", describe_list([x["recovery_counts"] for x in fc]))
        print("  recovery_counts==0: %.1f%%  >=1: %.1f%%  >=3: %.1f%%" % (
            pct([x["recovery_counts"] == 0 for x in fc]),
            pct([x["recovery_counts"] >= 1 for x in fc]),
            pct([x["recovery_counts"] >= 3 for x in fc]),
        ))
        print("stuck_counts:", describe_list([x["stuck_counts"] for x in fc]))
        print("collision_counts:", describe_list([x["collision_counts"] for x in fc]))
        print("final_clearance:", describe_list([x["final_clearance"] for x in fc]))
        print("  clearance<0.038(contact): %.1f%%  <0.06: %.1f%%  >0.10: %.1f%%" % (
            pct([x["final_clearance"] < 0.038 for x in fc]),
            pct([x["final_clearance"] < 0.06 for x in fc]),
            pct([x["final_clearance"] > 0.10 for x in fc]),
        ))
        print("final_nearest_other:", describe_list([x["nearest_other"] for x in fc]))
        print("path_length:", describe_list([x["path_length"] for x in fc]))
        print("tail_disp (last sampled points):", describe_list([x["tail_disp"] for x in fc]))
        print("spawn 5x5 bins (xbin,ybin)->count:", dict(sorted(Counter(
            (int(np.floor((x["spawn_pos"][0] + 1.0) / 0.4)), int(np.floor((x["spawn_pos"][1] + 1.0) / 0.4)))
            for x in fc
        ).items())))
        print("slot assignments of failed:", dict(sorted(Counter(x["slot"] for x in fc).items())))
        print("reachable false:", sum(not x["reachable"] for x in fc), " free_cell false:", sum(not x["free_cell"] for x in fc))
        # spatial bins
        xs = [x["final_pos"][0] for x in fc]
        ys = [x["final_pos"][1] for x in fc]
        print("final x range:", round(min(xs), 2), round(max(xs), 2), " y range:", round(min(ys), 2), round(max(ys), 2))
        bins = Counter()
        for x in fc:
            px, py = x["final_pos"]
            bins[(int(np.floor((px + 1.0) / 0.4)), int(np.floor((py + 1.0) / 0.4)))] += 1
        print("final position 5x5 bins (xbin,ybin)->count:", dict(sorted(bins.items())))
        print("final near boundary (|x|>0.9 or |y|>0.9): %.1f%%" % pct([abs(x["final_pos"][0]) > 0.9 or abs(x["final_pos"][1]) > 0.9 for x in fc]))
        print("final in upper half y>0: %.1f%%  lower half y<=0: %.1f%%" % (
            pct([x["final_pos"][1] > 0 for x in fc]), pct([x["final_pos"][1] <= 0 for x in fc])
        ))
        # failed cars close to goal but not in (0.18-0.3)?
        near = [x for x in fc if x["final_dist"] < 0.30]
        mid = [x for x in fc if 0.30 <= x["final_dist"] < 0.60]
        far = [x for x in fc if x["final_dist"] >= 0.60]
        print("failure bands: <0.30: %d  0.30-0.60: %d  >=0.60: %d" % (len(near), len(mid), len(far)))

    # compare failed vs arrived car metrics within same episodes
    arrived_rows = []
    for r in rows:
        g = geom.get(r["episode"], {})
        for i in range(5):
            if r["arrived"][i]:
                spawn = np.asarray(r["spawn"][i], dtype=float)
                arrived_rows.append(
                    {
                        "recovery_counts": int(r["recovery_counts"][i]),
                        "stuck_counts": int(r["stuck_counts"][i]),
                        "collision_counts": int(r["collision_counts"][i]),
                        "path_length": float(r["path_lengths"][i]),
                        "start_dist": float(np.linalg.norm(spawn - GOAL)),
                        "start_geo": float(g.get("start_geo", [np.nan] * 5)[i]),
                        "start_detour": float(g.get("start_detour", [np.nan] * 5)[i]),
                        "start_line_walls": int(g.get("start_hits", [0] * 5)[i]),
                    }
                )
    if fc and arrived_rows:
        print("\n-- failed vs arrived cars --")
        for key in (
            "recovery_counts",
            "stuck_counts",
            "collision_counts",
            "path_length",
            "start_dist",
            "start_geo",
            "start_detour",
            "start_line_walls",
        ):
            fv = np.asarray([x[key] for x in fc], dtype=float)
            av = np.asarray([x[key] for x in arrived_rows], dtype=float)
            print(
                f"{key}: failed mean={fv.mean():.2f} median={np.median(fv):.2f} | "
                f"arrived mean={av.mean():.2f} median={np.median(av):.2f}"
            )
    return fc


def paired(rows_a, rows_b, name_a, name_b):
    print("=" * 88)
    print(f"### paired comparison ({name_a} vs {name_b})")
    if len(rows_a) != len(rows_b):
        print("different episode count")
        return
    same_env = sum(
        1
        for a, b in zip(rows_a, rows_b)
        if np.allclose(a["walls"], b["walls"]) and np.allclose(a["spawn"], b["spawn"])
    )
    print(f"identical wall+spawn layouts: {same_env}/{len(rows_a)}")
    a_succ = {r["episode"] for r in rows_a if r["success"]}
    b_succ = {r["episode"] for r in rows_b if r["success"]}
    print(f"success: {name_a}={sorted(a_succ)} {name_b}={sorted(b_succ)} both={sorted(a_succ & b_succ)}")
    for a, b in zip(rows_a, rows_b):
        fa = set(np.where(~np.asarray(a["arrived"]))[0].tolist())
        fb = set(np.where(~np.asarray(b["arrived"]))[0].tolist())
        print(
            f"ep{a['episode']:2d} A: arr={int(np.sum(a['arrived']))} fail={sorted(fa)} "
            f"| B: arr={int(np.sum(b['arrived']))} fail={sorted(fb)} "
            f"| shared_fail={sorted(fa & fb)}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    all_rows = []
    for p in args.paths:
        rows = load(p)
        all_rows.append((os.path.basename(p), rows))
        analyze(os.path.basename(p), rows, max_steps=args.max_steps)
    if args.paired and len(all_rows) == 2:
        paired(all_rows[0][1], all_rows[1][1], all_rows[0][0], all_rows[1][0])


if __name__ == "__main__":
    main()
