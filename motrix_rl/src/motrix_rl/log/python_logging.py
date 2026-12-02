# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Temporary file routing for an explicit Python logging namespace."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def scoped_file_logging(scope: logging.Logger | str, path: Path) -> Iterator[None]:
    """Route a logger and its propagating descendants exclusively to a file.

    The scope's handlers, level and propagation are restored even on failure;
    borrowed handlers are never closed. This changes Python logging only, not
    stdout, stderr or native output. Descendants retain their own configuration.
    Like other logging configuration, this is process-global, not thread-local.
    """
    logger = logging.getLogger(scope) if isinstance(scope, str) else scope
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    try:
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        yield
    finally:
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate
        handler.close()
