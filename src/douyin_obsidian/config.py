from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


def validate_collection_url(collection_url: str) -> str:
    """Accept only a credential-free HTTPS Douyin collection navigation URL."""
    parsed = urlparse(collection_url)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("collection_url has an invalid port") from error
    if (
        parsed.scheme != "https"
        or parsed.hostname not in {"douyin.com", "www.douyin.com"}
        or parsed.username is not None
        or parsed.password is not None
        or port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("collection_url must be an HTTPS Douyin URL")
    return collection_url


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    vault_root: Path
    runtime_root: Path
    collection_url: str
    ollama_url: str
    ollama_model: str
    initial_limit: int
    process_limit: int
    max_attempts: int
    log_retention_days: int
    frame_interval_seconds: int
    max_frames: int

    @classmethod
    def load(cls, project_root: Path) -> "AppConfig":
        project_root = project_root.resolve()
        raw = json.loads(
            (project_root / "config" / "settings.json").read_text(encoding="utf-8")
        )
        vault_root = Path(raw["vault_root"]).resolve()
        runtime_root = Path(raw["runtime_root"]).resolve()
        if not vault_root.is_dir():
            raise ValueError(f"vault_root is not a directory: {vault_root}")
        if runtime_root == vault_root or runtime_root.is_relative_to(vault_root):
            raise ValueError("runtime_root must be outside vault_root")
        validate_collection_url(str(raw["collection_url"]))
        return cls(
            project_root=project_root,
            vault_root=vault_root,
            runtime_root=runtime_root,
            **{
                key: raw[key]
                for key in (
                    "collection_url",
                    "ollama_url",
                    "ollama_model",
                    "initial_limit",
                    "process_limit",
                    "max_attempts",
                    "log_retention_days",
                    "frame_interval_seconds",
                    "max_frames",
                )
            },
        )

    @property
    def chrome_profile(self) -> Path:
        return self.runtime_root / "data" / "chrome-profile"

    @property
    def database_path(self) -> Path:
        return self.runtime_root / "data" / "state.db"

    @property
    def logs_dir(self) -> Path:
        return self.runtime_root / "logs"

    @property
    def temp_dir(self) -> Path:
        return self.runtime_root / "temp"

    @property
    def models_dir(self) -> Path:
        return self.runtime_root / "models"

    @property
    def notes_root(self) -> Path:
        return self.vault_root / "抖音收藏" / "视频笔记"

    @property
    def index_path(self) -> Path:
        return self.vault_root / "抖音收藏" / "索引.md"

    def ensure_directories(self) -> None:
        for path in (
            self.chrome_profile,
            self.database_path.parent,
            self.logs_dir,
            self.temp_dir,
            self.models_dir,
            self.notes_root,
            self.index_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
