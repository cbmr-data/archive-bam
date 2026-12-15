# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import gzip
from pathlib import Path
from typing import IO, Literal, overload

@overload
def open(
    filename: str | Path,
    mode: Literal["rb"] = ...,
    compresslevel: int = ...,
    encoding: str | None = ...,
    errors: str | None = ...,
    newline: str | None = ...,
) -> IO[bytes]: ...
@overload
def open(
    filename: str | Path,
    mode: Literal["rt"] = ...,
    compresslevel: int = ...,
    encoding: str | None = ...,
    errors: str | None = ...,
    newline: str | None = ...,
) -> IO[str]: ...

class IGzipFile(gzip.GzipFile):
    def __init__(
        self,
        filename: str | Path | None = None,
        mode: Literal["rb", "wb", "ab", "xb"] | None = None,
        compresslevel: int = ...,
        fileobj: IO[bytes] | None = None,
        mtime: int | None = None,
    ) -> None: ...
