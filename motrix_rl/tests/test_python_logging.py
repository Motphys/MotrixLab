# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import io
import logging

import pytest

from motrix_rl.log.python_logging import scoped_file_logging


def test_scope_routes_descendants_only_and_restores_on_exception(tmp_path) -> None:
    scope = logging.getLogger("test_scoped_logging")
    sibling = logging.getLogger("test_scoped_logging_other")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    original_handlers, original_level, original_propagate = scope.handlers[:], scope.level, scope.propagate
    scope.handlers = [handler]
    scope.setLevel(logging.WARNING)
    scope.propagate = True
    path = tmp_path / "logs" / "learner.log"
    try:
        with pytest.raises(ValueError, match="learner failure"):
            with scoped_file_logging(scope, path):
                logging.getLogger("test_scoped_logging.learner").info("learner ready")
                sibling.warning("unrelated")
                try:
                    raise ValueError("learner failure")
                except ValueError:
                    scope.exception("update failed")
                    raise
        text = path.read_text()
        assert "learner ready" in text
        assert "Traceback (most recent call last)" in text
        assert "ValueError: learner failure" in text
        assert "unrelated" not in text
        assert not output.getvalue()
        assert scope.handlers == [handler]
        assert scope.level == logging.WARNING
        assert scope.propagate is True
        scope.warning("restored")
        assert "restored" in output.getvalue()
    finally:
        scope.handlers, scope.propagate = original_handlers, original_propagate
        scope.setLevel(original_level)
        handler.close()


def test_nested_scopes_restore_the_outer_file(tmp_path) -> None:
    outer, inner = tmp_path / "outer.log", tmp_path / "inner.log"
    logger = logging.getLogger("test_nested_logging")
    with scoped_file_logging("test_nested_logging", outer):
        logger.info("outer before")
        with scoped_file_logging(logger, inner):
            logger.info("inner only")
        logger.info("outer after")
    assert "outer before" in outer.read_text() and "outer after" in outer.read_text()
    assert "inner only" not in outer.read_text()
    assert "inner only" in inner.read_text()
