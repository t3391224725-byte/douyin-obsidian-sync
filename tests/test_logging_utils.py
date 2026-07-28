import logging

from douyin_obsidian.logging_utils import configure_logging


def test_log_file_redacts_secret_values(tmp_path):
    logger = configure_logging(tmp_path, retention_days=2)
    logger.warning("Cookie: abc Authorization: Bearer secret sessionid=xyz")

    text = (tmp_path / "sync.log").read_text(encoding="utf-8")
    assert "[REDACTED]" in text
    assert "abc" not in text
    assert "secret" not in text
    assert "xyz" not in text
