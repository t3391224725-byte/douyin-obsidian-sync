import logging
from logging.handlers import TimedRotatingFileHandler

from douyin_obsidian.logging_utils import configure_logging


def test_log_file_redacts_secret_values(tmp_path):
    logger = configure_logging(tmp_path, retention_days=2)
    logger.warning("Cookie: abc Authorization: Bearer secret sessionid=xyz")

    text = (tmp_path / "sync.log").read_text(encoding="utf-8")
    assert "[REDACTED]" in text
    assert "abc" not in text
    assert "secret" not in text
    assert "xyz" not in text


def test_log_file_redacts_complete_cookie_and_authorization_header_values(tmp_path):
    logger = configure_logging(tmp_path, retention_days=2)
    logger.warning(
        "Cookie: a=1; b=two, c=three\nAuthorization: Basic dXNlcjpwYXNz=="
    )
    text = (tmp_path / "sync.log").read_text(encoding="utf-8")
    for secret in ("a=1", "b=two", "c=three", "dXNlcjpwYXNz"):
        assert secret not in text
    assert text.count("[REDACTED]") >= 2


def test_logs_redact_urls_and_local_paths(tmp_path):
    logger = configure_logging(tmp_path, retention_days=2)
    logger.warning("https://example.test/media?q=secret C:\\Users\\secret\\file \\server\\share\\x file:///C:/private")
    text = (tmp_path / "sync.log").read_text(encoding="utf-8")
    assert "example.test" not in text and "C:\\Users" not in text and "server\\share" not in text


def test_reconfiguration_closes_old_file_handler_without_growing_handlers(tmp_path):
    logger = configure_logging(tmp_path, retention_days=2)
    old_file_handler = next(handler for handler in logger.handlers if isinstance(handler, TimedRotatingFileHandler))
    configure_logging(tmp_path, retention_days=2)
    assert old_file_handler._closed
    assert len(logger.handlers) == 2
