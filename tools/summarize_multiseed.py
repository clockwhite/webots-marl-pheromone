"""汇总多样本（多 seed）2000 步评估：P4 final（P7 规则）vs 参考仓 actor。

seed 0 使用已有 30 局，seed 1..5 各 10 局（logs/multiseed）。
输出每 seed 和合并后的 success/arrived/collisions/steps 以及 Wilson 95% CI。
"""

import csv
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_STEPS = 2000


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, center - half), min(1.0, center + half)


def load_p4(seed):
    if seed == 0:
        path = os.path.join(ROOT, "logs", "diag_p4_final_2000_30.jsonl")
    else:
        path = os.path.join(ROOT, "logs", "multiseed", f"p4_seed{seed}_10.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for r in rows:
        out.append(
            {
                "seed": seed,
                "episode": int(r["episode"]),
                "success": bool(r["success"]),
                "arrived": float(np.mean(r["arrived"])),
                "collisions": float(r["collisions"]),
                "steps": float(r["steps"]),
            }
        )
    return out


def load_ref(seed):
    if seed == 0:
        path = os.path.join(ROOT, "logs", "ref_2000_eval", "eval_reference.csv")
    else:
        path = os.path.join(
            ROOT, "logs", "multiseed", f"ref_seed{seed}", "eval_reference.csv"
        )
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(
                {
                    "seed": seed,
                    "episode": int(r["episode"]),
                    "success": bool(float(r["success"]) >= 1.0),
                    "arrived": float(r["arrived_frac"]),
                    "collisions": float(r["collisions"]),
                    "steps": float(r["steps"]),
                }
            )
    return out


def metrics(rows):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    p, lo, hi = wilson(k, n)
    return {
        "n": n,
        "k": k,
        "success": p,
        "ci_lo": lo,
        "ci_hi": hi,
        "arrived": float(np.mean([r["arrived"] for r in rows])),
        "collisions": float(np.mean([r["collisions"] for r in rows])),
        "collisions_se": float(
            np.std([r["collisions"] for r in rows], ddof=1) / math.sqrt(n)
        )
        if n > 1
        else 0.0,
        "steps": float(np.mean([r["steps"] for r in rows])),
    }


def main():
    seeds = [0, 1, 2, 3, 4, 5]
    p4 = []
    ref = []
    print("seed | method | n | success (95% CI) | arrived | collisions | steps")
    for seed in seeds:
        a = load_p4(seed)
        b = load_ref(seed)
        p4 += a
        ref += b
        ma, mb = metrics(a), metrics(b)
        for name, m in (("P4+P7", ma), ("ref", mb)):
            print(
                f"{seed:>4} | {name:>6} | {m['n']:>2} | "
                f"{m['success'] * 100:5.1f}% ({m['ci_lo'] * 100:5.1f}-{m['ci_hi'] * 100:5.1f}%) | "
                f"{m['arrived'] * 100:5.1f}% | {m['collisions']:6.2f} | {m['steps']:6.1f}"
            )
        print()
    print("=" * 90)
    for name, rows in (("P4+P7", p4), ("ref", ref)):
        m = metrics(rows)
        print(
            f"POOLED {name:>6}: n={m['n']} success={m['success'] * 100:.1f}% "
            f"(95% CI {m['ci_lo'] * 100:.1f}-{m['ci_hi'] * 100:.1f}%) "
            f"arrived={m['arrived'] * 100:.1f}% "
            f"collisions={m['collisions']:.2f}±{1.96 * m['collisions_se']:.2f} "
            f"steps={m['steps']:.1f}"
        )
    # paired by (seed, episode)
    amap = {(r["seed"], r["episode"]): r for r in p4}
    bmap = {(r["seed"], r["episode"]): r for r in ref}
    common = sorted(set(amap) & set(bmap))
    print(f"\npaired episodes: {len(common)}")
    only_a = sum(1 for k in common if amap[k]["success"] and not bmap[k]["success"])
    only_b = sum(1 for k in common if bmap[k]["success"] and not amap[k]["success"])
    print(f"success discordant: P4-only={only_a} ref-only={only_b}")
    dcoll = np.array([bmap[k]["collisions"] - amap[k]["collisions"] for k in common])
    print(
        f"collisions diff (ref - P4): mean={dcoll.mean():.2f} median={np.median(dcoll):.1f} "
        f"P4 lower={int((dcoll > 0).sum())} equal={int((dcoll == 0).sum())} P4 higher={int((dcoll < 0).sum())}"
    )


if __name__ == "__main__":
    main()
