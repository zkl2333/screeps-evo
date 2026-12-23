"""冻结盲测终考（seed 1001..1016）+ 验证集评估并生成中文 HTML 回放战报。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch

from bridge.paths import repo_root
from zero.learner_bc import load_model_from_checkpoint
from zero.model import count_parameters
from zero.report_template import render_report_html
from zero.rollout import evaluate_seeds_parallel, summarize_eval
from zero.schema import cumulative_controller_energy


def _teacher_row_summary(raw: dict[str, Any]) -> dict[str, Any]:
    end_lvl = int(raw.get("endCtrlLevel", raw.get("maxRcl", 1)))
    end_prog = int(raw.get("endCtrlProgress", 0))
    return {
        "seed": int(raw["seed"]),
        "room": raw.get("room", ""),
        "sources": int(raw.get("sources", 0)),
        "maxRcl": int(raw.get("maxRcl", 1)),
        "tRcl2": raw.get("tRcl2"),
        "tRcl3": raw.get("tRcl3"),
        "steadyPassed": bool(raw.get("steadyPassed", False)),
        "endCtrlLevel": end_lvl,
        "endCtrlProgress": end_prog,
        "endCumulativeEnergy": cumulative_controller_energy(end_lvl, end_prog),
    }


def _summarize_teacher(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    passed = [r for r in rows if r["steadyPassed"]]
    times = [int(r["tRcl3"]) for r in passed if r.get("tRcl3") is not None]
    return {
        "count": total,
        "steadyPassed": len(passed),
        "passRate": round(len(passed) / total, 4) if total else 0.0,
        "tRcl3Mean": round(statistics.mean(times), 2) if times else None,
        "tRcl3Median": round(float(statistics.median(times)), 2) if times else None,
        "tRcl3Min": min(times) if times else None,
        "tRcl3Max": max(times) if times else None,
        "meanEndCumEnergy": round(statistics.mean(int(r["endCumulativeEnergy"]) for r in rows), 1) if rows else 0.0,
    }


def _paired_rows(t_rows: list[dict[str, Any]], s_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    s_map = {int(r["seed"]): r for r in s_rows}
    out = []
    for tr in t_rows:
        sr = s_map[int(tr["seed"])]
        out.append({"seed": tr["seed"], "sources": tr["sources"], "teacher": tr, "student": sr})
    return out


def _align_on_teacher_passed(paired: list[dict[str, Any]]) -> dict[str, Any]:
    sub = [p for p in paired if p["teacher"]["steadyPassed"]]
    s_pass = [p for p in sub if p["student"]["steadyPassed"]]
    both_ratios = [
        float(p["student"]["tRcl3"]) / float(p["teacher"]["tRcl3"])
        for p in s_pass
        if p["student"].get("tRcl3") and p["teacher"].get("tRcl3")
    ]
    upsets = [
        int(p["seed"])
        for p in paired
        if (p["student"]["steadyPassed"] and not p["teacher"]["steadyPassed"])
        or (p["student"]["steadyPassed"] and p["teacher"]["steadyPassed"] and p["student"]["tRcl3"] < p["teacher"]["tRcl3"])
    ]
    return {
        "count": len(sub),
        "studentPassed": len(s_pass),
        "studentPassRate": round(len(s_pass) / len(sub), 4) if sub else 0.0,
        "pairedMedianRatio": round(float(statistics.median(both_ratios)), 4) if both_ratios else None,
        "pairedMeanRatio": round(statistics.mean(both_ratios), 4) if both_ratios else None,
        "studentBeatsOrUpsetsSeeds": upsets,
    }


def _pick_replay_seeds(test_paired: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """自动挑选 3 局代表性盲测回放（双矿速通局、单矿最佳局、老师卡住/最难局）。"""
    picked: list[tuple[int, str]] = []
    used: set[int] = set()

    two_src = [p for p in test_paired if p["sources"] == 2]
    two_pass = [p for p in two_src if p["student"]["steadyPassed"]]
    if two_pass:
        best2 = min(two_pass, key=lambda p: int(p["student"]["tRcl3"]))
        picked.append((int(best2["seed"]), "双矿速通局"))
        used.add(int(best2["seed"]))
    elif two_src:
        best2 = max(two_src, key=lambda p: int(p["student"]["endCumulativeEnergy"]))
        picked.append((int(best2["seed"]), "双矿代表局"))
        used.add(int(best2["seed"]))

    one_src = [p for p in test_paired if p["sources"] == 1 and int(p["seed"]) not in used]
    one_pass = [p for p in one_src if p["student"]["steadyPassed"]]
    if one_pass:
        best1 = min(one_pass, key=lambda p: int(p["student"]["tRcl3"]))
        picked.append((int(best1["seed"]), "单矿通关局"))
        used.add(int(best1["seed"]))
    elif one_src:
        best1 = max(one_src, key=lambda p: int(p["student"]["endCumulativeEnergy"]))
        picked.append((int(best1["seed"]), "单矿最高进度局"))
        used.add(int(best1["seed"]))

    # 第三局优先挑 #1012（老师规划卡住的双矿图）或学生与老师差异最大的局。
    rem = [p for p in test_paired if int(p["seed"]) not in used]
    hard = next((p for p in rem if int(p["seed"]) == 1012), None)
    if hard is None and rem:
        hard = max(rem, key=lambda p: abs(int(p["student"]["endCumulativeEnergy"]) - int(p["teacher"]["endCumulativeEnergy"])))
    if hard is not None:
        label = "老师卡住#1012" if int(hard["seed"]) == 1012 else "差异对照局"
        picked.append((int(hard["seed"]), label))
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="执行唯一一次 M1 盲测终考并产出 JSON 与自包含 HTML 战报。")
    parser.add_argument("--ckpt", default="checkpoints/m1_bc_best.pt")
    parser.add_argument("--baseline", default="data/benchmarks/rcl3_teacher_baseline.json")
    parser.add_argument("--eval-out", default="data/benchmarks/rcl3_m1_bc_eval.json")
    parser.add_argument("--report-out", default="data/reports/m1_bc_report.html")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-ticks", type=int, default=10_000)
    parser.add_argument("--post-rcl3-ticks", type=int, default=300)
    parser.add_argument("--replay-stride", type=int, default=40)
    parser.add_argument("--temp", type=float, default=-1.0, help="<0 表示自动读取 checkpoint meta 中 val 选优的温度。")
    parser.add_argument("--spawn-temp", type=float, default=-1.0)
    parser.add_argument("--build-temp", type=float, default=-1.0)
    parser.add_argument("--body-temp", type=float, default=-1.0)
    parser.add_argument("--build-xy-temp", type=float, default=-1.0)
    args = parser.parse_args()

    root = repo_root()
    ckpt_path = root / args.ckpt
    baseline = json.loads((root / args.baseline).read_text(encoding="utf-8"))
    model, meta = load_model_from_checkpoint(str(ckpt_path), torch.device("cpu"))
    n_params = count_parameters(model)
    ckpt_mb = round(ckpt_path.stat().st_size / 1e6, 2)

    t_all = float(meta.get("temperature", 0.0)) if args.temp < 0 else args.temp
    t_sp = float(meta.get("spawnTemperature", t_all)) if args.spawn_temp < 0 else args.spawn_temp
    t_bd = float(meta.get("buildTemperature", t_all)) if args.build_temp < 0 else args.build_temp
    t_body = float(meta.get("bodyTemperature", 0.0)) if args.body_temp < 0 else args.body_temp
    t_bxy = float(meta.get("buildXyTemperature", 0.0)) if args.build_xy_temp < 0 else args.build_xy_temp

    val_teacher = [_teacher_row_summary(r) for r in baseline["results"] if r.get("split") == "val"]
    test_teacher = [_teacher_row_summary(r) for r in baseline["results"] if r.get("split") == "test"]
    val_seeds = [r["seed"] for r in val_teacher]
    test_seeds = [r["seed"] for r in test_teacher]

    print(
        f"Evaluating {args.ckpt} ({ckpt_mb} MB fp16, temps={[t_all, t_sp, t_bd]}) "
        f"on val={len(val_seeds)} & frozen test={len(test_seeds)} (workers={args.workers})...",
        file=sys.stderr,
    )
    t0 = time.perf_counter()
    val_student = evaluate_seeds_parallel(
        str(ckpt_path), val_seeds, workers=args.workers, device_name="cpu",
        temperature=t_all, spawn_temperature=t_sp, build_temperature=t_bd,
        body_temperature=t_body, build_xy_temperature=t_bxy,
        max_ticks=args.max_ticks, post_rcl3_ticks=args.post_rcl3_ticks,
    )
    test_student = evaluate_seeds_parallel(
        str(ckpt_path), test_seeds, workers=args.workers, device_name="cpu",
        temperature=t_all, spawn_temperature=t_sp, build_temperature=t_bd,
        body_temperature=t_body, build_xy_temperature=t_bxy,
        max_ticks=args.max_ticks, post_rcl3_ticks=args.post_rcl3_ticks,
    )

    val_paired = _paired_rows(val_teacher, val_student)
    test_paired = _paired_rows(test_teacher, test_student)
    test_aligned = _align_on_teacher_passed(test_paired)

    # 按实跑成绩自动挑选 3 局盲测代表局重新采集关键帧回放（保证 HTML 体积 < 2 MB）。
    replay_picks = _pick_replay_seeds(test_paired)
    replay_ids = {s for s, _ in replay_picks}
    print(f"Capturing replays for seeds={replay_picks} stride={args.replay_stride}...", file=sys.stderr)
    replay_runs = evaluate_seeds_parallel(
        str(ckpt_path), [s for s, _ in replay_picks], workers=min(args.workers, 3), device_name="cpu",
        temperature=t_all, spawn_temperature=t_sp, build_temperature=t_bd,
        body_temperature=t_body, build_xy_temperature=t_bxy,
        max_ticks=args.max_ticks, post_rcl3_ticks=args.post_rcl3_ticks,
        replay_seeds=replay_ids, replay_stride=args.replay_stride,
    )
    label_map = dict(replay_picks)
    replays = []
    for rr in replay_runs:
        rp = rr.get("replay")
        if rp is not None:
            rp["label"] = label_map.get(int(rr["seed"]), f"盲测#{rr['seed']}")
            replays.append(rp)

    first_ens = [r["firstSpawnEnergy"] for r in (val_student + test_student) if r.get("firstSpawnEnergy") is not None]
    eval_payload = {
        "schemaVersion": 1,
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": args.ckpt,
        "maxTicks": args.max_ticks,
        "postRcl3Ticks": args.post_rcl3_ticks,
        "wallSecondsTotal": round(time.perf_counter() - t0, 2),
        "meta": {
            "nParams": n_params,
            "ckptSizeMB": ckpt_mb,
            "bestEpoch": meta.get("epoch"),
            "trainEpisodes": meta.get("trainEpisodes"),
            "temperatures": [t_all, t_sp, t_bd, t_body, t_bxy],
            "meanFirstSpawnEnergy": round(statistics.mean(first_ens), 1) if first_ens else None,
        },
        "summary": {
            "val": {
                "teacher": _summarize_teacher(val_teacher),
                "student": summarize_eval(val_student),
            },
            "test": {
                "teacher": _summarize_teacher(test_teacher),
                "student": summarize_eval(test_student),
            },
            "testBySource": {
                "1_source": {
                    "teacher": _summarize_teacher([r for r in test_teacher if r["sources"] == 1]),
                    "student": summarize_eval([r for r in test_student if r["sources"] == 1]),
                },
                "2_source": {
                    "teacher": _summarize_teacher([r for r in test_teacher if r["sources"] == 2]),
                    "student": summarize_eval([r for r in test_student if r["sources"] == 2]),
                },
            },
            "testOnTeacherPassed": test_aligned,
        },
        "rows": {
            "val": val_paired,
            "test": test_paired,
        },
    }

    eval_out = root / args.eval_out
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 生成零外部依赖中文 HTML 战报；若体积超 1.9 MB 自动加大步长重抽一次。
    report_out = root / args.report_out
    report_out.parent.mkdir(parents=True, exist_ok=True)
    html = render_report_html({**eval_payload, "replays": replays})
    if len(html.encode("utf-8")) > 1_900_000:
        for rp in replays:
            rp["frames"] = rp["frames"][::2]
        html = render_report_html({**eval_payload, "replays": replays})
    report_out.write_text(html, encoding="utf-8")
    html_mb = report_out.stat().st_size / 1e6

    print(f"Wrote eval JSON -> {eval_out}", file=sys.stderr)
    print(f"Wrote HTML report -> {report_out} ({html_mb:.2f} MB)", file=sys.stderr)
    print(json.dumps(eval_payload["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
