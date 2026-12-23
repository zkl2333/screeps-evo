"""bridge.paths 在 monorepo 子目录、worktree 与直接克隆布局下的解析单测。"""

from pathlib import Path

import pytest

from bridge import paths


@pytest.fixture(autouse=True)
def _clear_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SCREEPS_WORLD_ROOT",
        "ZERO_TRACES_DIR",
        "ZERO_SIM_BIN",
        "CARGO_TARGET_DIR",
        "KREBS_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)


def _mock_git_common_dir(monkeypatch: pytest.MonkeyPatch, common_dir: Path | None) -> None:
    def fake_check_output(cmd, **kwargs):
        if common_dir is None:
            raise paths.subprocess.CalledProcessError(128, cmd)
        return str(common_dir) + "\n"

    monkeypatch.setattr(paths.subprocess, "check_output", fake_check_output)


@pytest.mark.parametrize(
    "rel_repo,rel_common,expected_rel",
    [
        ("screeps-lab/rl", "screeps-lab/.git", "screepsWorld"),
        ("screeps-evo/rl", "screeps-evo/.git", "screepsWorld"),
        (".worktrees/feat-a/rl", "screeps-lab/.git", "screepsWorld"),
        ("screeps-lab.worktrees/feat-b/rl", "screeps-lab/.git", "screepsWorld"),
        ("screeps-evo.worktrees/feat-c/rl", "screeps-evo/.git", "screepsWorld"),
    ],
)
def test_world_root_layouts_under_screeps_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rel_repo: str,
    rel_common: str,
    expected_rel: str,
) -> None:
    repo = tmp_path / "screepsWorld" / rel_repo
    repo.mkdir(parents=True)
    common = tmp_path / "screepsWorld" / rel_common
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    _mock_git_common_dir(monkeypatch, common)

    assert paths.world_root() == tmp_path / expected_rel


@pytest.mark.parametrize("repo_name", ["screeps-lab", "screeps-evo"])
def test_world_root_direct_standalone_clone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo_name: str,
) -> None:
    world = tmp_path / "workspace"
    repo = world / repo_name / "rl"
    repo.mkdir(parents=True)
    common = world / repo_name / ".git"
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    _mock_git_common_dir(monkeypatch, common)

    assert paths.world_root() == world


def test_world_root_git_failure_worktree_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = tmp_path / "screepsWorld"
    repo = world / "screeps-lab.worktrees" / "feat-x" / "rl"
    repo.mkdir(parents=True)
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    _mock_git_common_dir(monkeypatch, None)

    assert paths.world_root() == world


def test_world_root_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "custom-world"
    monkeypatch.setenv("SCREEPS_WORLD_ROOT", str(target / ".." / "custom-world"))
    assert paths.world_root() == target.resolve()


def test_real_repo_root_is_rl_subdir() -> None:
    root = paths.repo_root()
    assert root.name == "rl"
    assert (root / "pyproject.toml").is_file()
    assert (root / "Cargo.toml").is_file()


def test_packed_traces_dir_respects_zero_traces_dir_over_existing_local_packed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_repo = tmp_path / "monorepo" / "rl"
    local_packed = local_repo / "data" / "traces" / "packed"
    local_packed.mkdir(parents=True)
    custom_traces = tmp_path / "external" / "traces"
    # 故意不创建 custom_traces/packed，验证环境变量无条件优先（逆向反例）
    monkeypatch.setattr(paths, "repo_root", lambda: local_repo)
    monkeypatch.setattr(
        paths, "_project_root_candidates", lambda: [local_repo]
    )
    monkeypatch.setenv("ZERO_TRACES_DIR", str(custom_traces / "sub" / ".."))

    assert paths.traces_dir() == custom_traces.resolve()
    assert paths.packed_traces_dir() == (custom_traces / "packed").resolve()


def test_traces_fallback_to_legacy_sibling_zero_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = tmp_path / "screepsWorld"
    local_repo = world / "screeps-lab.worktrees" / "feat-x" / "rl"
    local_repo.mkdir(parents=True)
    legacy_packed = world / "screeps-zero" / "data" / "traces" / "packed"
    legacy_packed.mkdir(parents=True)

    monkeypatch.setattr(paths, "repo_root", lambda: local_repo)
    monkeypatch.setattr(
        paths, "_project_root_candidates", lambda: [local_repo, world / "screeps-zero"]
    )
    monkeypatch.setattr(
        paths, "_git_common_dir", lambda root: None
    )

    assert paths.packed_traces_dir() == legacy_packed.resolve()
    assert paths.traces_dir() == (legacy_packed.parent).resolve()
