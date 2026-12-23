"""目标级移动策略在免 V8 `zero-sim` 上的逐图闭环物理诊断 CLI（严格冻结盲测 seed >= 1001）。

示例：
PYTHONPATH=. uv run python -m scripts.diagnose_policy --ckpt data/runs/pf_rcl2_gate1/best_fp16.pt --seeds 501,502,503,504,505,506,507,508 --max-ticks 2500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bridge.paths import repo_root
from zero.rollout import evaluate_seeds_parallel, summarize_eval


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seeds", default="501,502,503,504,505,506,507,508")
    p.add_argument("--max-ticks", type=int, default=10_000)
    p.add_argument("--post-rcl3-ticks", type=int, default=300)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--temps", default="0,0,0,0,0", help="temperature,spawn,build,body,build_xy")
    p.add_argument("--out", default="", help="结果 JSON 输出路径（留空仅打印）")
    args = p.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if any(s <= 0 or s >= 1001 for s in seeds):
        raise SystemExit("红线：严禁评估盲测集 seed >= 1001。")
    ckpt = Path(args.ckpt)
    if not ckpt.is_absolute():
        ckpt = repo_root() / ckpt

    t_all, t_sp, t_bd, t_body, t_bxy = [float(x) for x in args.temps.split(",")]
    rows = evaluate_seeds_parallel(
        str(ckpt),
        seeds,
        workers=args.workers,
        device_name="cpu",
        temperature=t_all,
        spawn_temperature=t_sp,
        build_temperature=t_bd,
        body_temperature=t_body,
        build_xy_temperature=t_bxy,
        max_ticks=args.max_ticks,
        post_rcl3_ticks=args.post_rcl3_ticks,
    )
    for r in rows:
        r["gate1Passed"] = bool(int(r["maxRcl"]) >= 2 and int(r["cumE"]) >= 200)
        r["passed"] = r["gate1Passed"]
    summary = summarize_eval(rows)
    gate1_n = sum(1 for r in rows if r["gate1Passed"])
    summary["gate1PassedCount"] = gate1_n
    out: dict[str, Any] = {"ckpt": str(ckpt), "maxTicks": args.max_ticks, "summary": summary, "rows": rows}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
