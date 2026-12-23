"""动态解析 monorepo 内 `rl/` 根目录、screepsWorld 父目录与依赖产物路径。

本模块不写死任何本机绝对路径。`repo_root()` 始终指向 `rl/` 项目目录。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess


def repo_root() -> Path:
    """返回 `rl/` 项目根目录（包含 pyproject.toml 与 Cargo.toml 的目录）。"""
    return Path(__file__).resolve().parent.parent


def _git_common_dir(root: Path) -> Path | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return Path(out).resolve() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _is_worktrees_dir(name: str) -> bool:
    return name == ".worktrees" or name.endswith(".worktrees")


def world_root() -> Path:
    """定位 screepsWorld 父级目录，兼容合仓、旧命名、worktree 与直接单仓克隆。"""
    env = os.environ.get("SCREEPS_WORLD_ROOT")
    if env:
        return Path(env).resolve()

    root = repo_root()
    for anc in root.parents:
        if anc.name == "screepsWorld":
            return anc

    common = _git_common_dir(root)
    if common is not None:
        main_worktree = common.parent
        for anc in main_worktree.parents:
            if anc.name == "screepsWorld":
                return anc
        if _is_worktrees_dir(root.parent.name):
            return root.parent.parent
        return main_worktree.parent

    if _is_worktrees_dir(root.parent.name):
        return root.parent.parent
    if _is_worktrees_dir(root.parent.parent.name):
        return root.parent.parent.parent
    return root.parent.parent


def _main_worktree_root() -> Path | None:
    common = _git_common_dir(repo_root())
    return common.parent if common is not None else None


def _project_root_candidates() -> list[Path]:
    """按优先级返回可作为 zero-sim / data 真源的候选项目根目录（rl/ 或旧 screeps-zero/）。"""
    candidates: list[Path] = [repo_root()]
    main_wt = _main_worktree_root()
    if main_wt is not None:
        candidates.append(main_wt / "rl")
    candidates.extend(
        [
            world_root() / "screeps-lab" / "rl",
            world_root() / "screeps-zero",
        ]
    )
    unique: list[Path] = []
    for cand in candidates:
        resolved = cand.resolve()
        if resolved not in unique:
            unique.append(resolved)
    return unique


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
    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target)
        candidates.extend([ct / "release/zero-sim", ct / "debug/zero-sim"])
    for proj in _project_root_candidates():
        candidates.extend([proj / "target/release/zero-sim", proj / "target/debug/zero-sim"])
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
    """定位录制轨迹根目录；worktree 缺失时回退主仓库 rl/ 或同级遗留 screeps-zero。"""
    env = os.environ.get("ZERO_TRACES_DIR")
    if env:
        return Path(env).resolve()
    for proj in _project_root_candidates():
        cand = proj / "data" / "traces"
        if cand.exists():
            return cand
    return repo_root() / "data" / "traces"


def packed_traces_dir() -> Path:
    """定位紧凑 `.npz` 老师轨迹目录；优先尊重 ZERO_TRACES_DIR，其次回退已有目录。"""
    env = os.environ.get("ZERO_TRACES_DIR")
    if env:
        return Path(env).resolve() / "packed"
    for proj in _project_root_candidates():
        cand = proj / "data" / "traces" / "packed"
        if cand.exists():
            return cand
    return traces_dir() / "packed"
