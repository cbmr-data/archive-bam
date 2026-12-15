# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import os
import tempfile
from collections.abc import Iterable

from nox import Session, options
from nox_uv import session

options.default_venv_backend = "uv"
options.sessions = [
    "precommit",
    "style",
    "lints",
    "typing",
    "fast_tests",
]

QUIET = True
SOURCES = (
    "noxfile.py",
    "src",
    "tests",
)


@session(uv_groups=["precommit"], uv_quiet=QUIET)
def precommit(session: Session) -> None:
    session.run("prek", "run", "--all-files", "--skip", "no-commit-to-branch")


@session(uv_groups=["linting"], uv_quiet=QUIET)
def style(session: Session) -> None:
    session.run("ruff", "format", "--check", *SOURCES)


@session(uv_groups=["linting"], uv_quiet=QUIET)
def lints(session: Session) -> None:
    session.run("ruff", "check", *SOURCES)


@session(uv_groups=["typing"], uv_quiet=QUIET)
def typing(session: Session) -> None:
    session.run("ty", "check", *SOURCES)


@session(uv_groups=["testing"], uv_quiet=QUIET)
def tests(session: Session) -> None:
    session.run(
        *_pytest(slow=False, coverage=True),
        env={"COVERAGE_FILE": os.path.join(tempfile.gettempdir(), "coverage")},  # noqa: PTH118
    )


@session(uv_groups=["testing"], uv_quiet=QUIET)
def fast_tests(session: Session) -> None:
    session.run(*_pytest(slow=False))


@session(uv_groups=["testing"], uv_quiet=QUIET)
def slow_tests(session: Session) -> None:
    session.run(*_pytest(slow=True))


def _pytest(*, slow: bool | None = None, coverage: bool = False) -> Iterable[str]:
    yield from (
        "python3",
        # Run tests in development mode (enables extra checks)
        "-X",
        "dev",
        # Treat warnings (deprections, etc.) as errors
        "-Werror",
        "-m",
        "pytest",
        "--quiet",
    )

    if slow is not None:
        yield "-m"
        yield "slow" if slow else "not slow"

    if coverage:
        yield from (
            "--cov-branch",
            "tests",
            "--cov",
            "archive_bam",
            "--cov",
            "tests",
            "--cov-report=lcov",
            "--cov-report=term-missing:skip-covered",
        )
