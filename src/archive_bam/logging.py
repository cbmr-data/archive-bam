# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import sys
from logging import Logger
from typing import Literal, TypeAlias

import colorlog

LogLevel: TypeAlias = Literal["NOTSET", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]  # noqa: UP040

DEFAULT_FMT = "%(cyan)s%(asctime)s %(log_color)s%(levelname)s%(reset)s %(message)s"


def install(
    log_level: LogLevel,
    *,
    fmt: str = DEFAULT_FMT,
    millisecond: bool = False,
) -> Logger:
    datefmt = None if millisecond else "%Y-%m-%d %H:%M:%S"
    formatter = colorlog.ColoredFormatter(
        no_color=sys.stdout.isatty(),
        datefmt=datefmt,
        fmt=fmt,
    )

    handler = colorlog.StreamHandler()
    handler.setFormatter(formatter)

    logger = colorlog.getLogger()
    logger.setLevel(log_level)
    logger.addHandler(handler)

    return logger
