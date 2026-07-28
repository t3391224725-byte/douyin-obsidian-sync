import json
from pathlib import Path

import pytest

from douyin_obsidian.config import AppConfig


def write_settings(project: Path, vault: Path, runtime: Path) -> None:
    (project / "config").mkdir(parents=True)
    (project / "config" / "settings.json").write_text(
        json.dumps(
            {
                "vault_root": str(vault),
                "runtime_root": str(runtime),
                "collection_url": "https://www.douyin.com/user/self?showTab=collection",
                "ollama_url": "http://127.0.0.1:11434",
                "ollama_model": "qwen3:4b-instruct",
                "initial_limit": 100,
                "process_limit": 20,
                "max_attempts": 3,
                "log_retention_days": 30,
                "frame_interval_seconds": 5,
                "max_frames": 120,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_load_resolves_exact_output_and_private_runtime_paths(tmp_path: Path) -> None:
    project = tmp_path / "project"
    vault = tmp_path / "vault"
    runtime = tmp_path / "local" / "DouyinObsidianSync"
    vault.mkdir()
    write_settings(project, vault, runtime)

    config = AppConfig.load(project)

    assert config.notes_root == vault / "抖音收藏" / "视频笔记"
    assert config.index_path == vault / "抖音收藏" / "索引.md"
    assert config.chrome_profile == runtime / "data" / "chrome-profile"
    assert config.database_path == runtime / "data" / "state.db"
    assert not config.runtime_root.is_relative_to(config.vault_root)


def test_load_rejects_runtime_inside_vault(tmp_path: Path) -> None:
    project = tmp_path / "project"
    vault = tmp_path / "vault"
    vault.mkdir()
    write_settings(project, vault, vault / ".private")

    with pytest.raises(ValueError, match="runtime_root must be outside vault_root"):
        AppConfig.load(project)


def test_ensure_directories_creates_only_expected_roots(tmp_path: Path) -> None:
    project = tmp_path / "project"
    vault = tmp_path / "vault"
    runtime = tmp_path / "runtime"
    vault.mkdir()
    write_settings(project, vault, runtime)
    config = AppConfig.load(project)

    config.ensure_directories()

    assert config.chrome_profile.is_dir()
    assert config.logs_dir.is_dir()
    assert config.temp_dir.is_dir()
    assert config.models_dir.is_dir()
    assert config.notes_root.is_dir()
