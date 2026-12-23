"""动态解析仓库根目录、同级依赖仓库与 `zero-sim` 编译产物路径。

本模块不写死任何本机绝对路径。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess


def repo_root() -> Path:
    """返回当前 git 工作树根目录。"""
    return Path(__file__).resolve().parent.parent


def world_root() -> Path:
    """基于 git common dir 动态定位父级 `screepsWorld` 目录。"""
    env = os.environ.get("SCREEPS_WORLD_ROOT")
    if env:
        return Path(env).resolve()

    root = repo_root()
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            # <world_root>/screeps-zero/.git -> <world_root>
            return Path(out).resolve().parent.parent
    except (OSError, subprocess.SubprocessError):
        pass

    # 回退：兼容标准克隆或 .worktrees 目录布局。
    if root.parent.name.endswith(".worktrees"):
        return root.parent.parent.parent
    return root.parent


def krebs_root() -> Path:
    env = os.environ.get("KREBS_ROOT")
    if env:
        return Path(env).resolve()
    local_link = repo_root() / ".krebs"
    if local_link.exists():
        return local_link.resolve()
    return world_root() / "krebs"


def teacher_bot_path() -> Path:
    env = os.environ.get("TEACHER_BOT_PATH")
    if env:
        return Path(env).resolve()
    return world_root() / "screeps-bot" / "dist" / "main.js"


def zero_sim_bin() -> Path:
    env = os.environ.get("ZERO_SIM_BIN")
    if env:
        return Path(env).resolve()
    root = repo_root()
    main_repo = world_root() / "screeps-zero"
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target)
        candidates.extend([ct / "release/zero-sim", ct / "debug/zero-sim"])
    candidates.extend([root / "target/release/zero-sim", root / "target/debug/zero-sim"])
    if main_repo != root:
        candidates.extend([main_repo / "target/release/zero-sim", main_repo / "target/debug/zero-sim"])
    for cand in candidates:
        if cand.exists():
            return cand
    try:
        out = subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"],
            cwd=str(root),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        tdir = Path(json.loads(out)["target_directory"])
        for rel in ("release/zero-sim", "debug/zero-sim"):
            cand = tdir / rel
            if cand.exists():
                return cand
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        pass
    return root / "target/release/zero-sim"


def traces_dir() -> Path:
    """定位录制轨迹根目录；worktree 缺失时零拷贝回退至同级主仓库。"""
    env = os.environ.get("ZERO_TRACES_DIR")
    if env:
        return Path(env).resolve()
    local = repo_root() / "data" / "traces"
    if local.exists():
        return local
    main_traces = world_root() / "screeps-zero" / "data" / "traces"
    if main_traces.exists():
        return main_traces
    return local


def packed_traces_dir() -> Path:
    """定位紧凑 `.npz` 老师轨迹目录；worktree 缺失时零拷贝回退至同级主仓库。"""
    local = repo_root() / "data" / "traces" / "packed"
    if local.exists():
        return local
    main_packed = world_root() / "screeps-zero" / "data" / "traces" / "packed"
    if main_packed.exists():
        return main_packed
    return traces_dir() / "packed"
