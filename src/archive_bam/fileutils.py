# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import io
from pathlib import Path
from typing import IO, override

import isal.igzip


def open_ro(filename: Path) -> IO[str]:
    """Opens a (possibly gzip compressed) file in read-only mode. The content is
    decoded as ASCII, independent of the locale; other bytes are decoded as lone
    surrogates (`surrogateescape`), so that they can be detected or restored. Lines
    are only terminated by `\\n`, and line terminators are kept."""
    handle = filename.open("rb")

    try:
        header = handle.peek(2)
        if header.startswith(b"\x1f\x8b"):
            return _text_wrapper(_IGzipFile(fileobj=handle, mode="rb"))
        else:
            return _text_wrapper(handle)
    except Exception:
        handle.close()
        raise


def _text_wrapper(handle: io.BufferedReader | isal.igzip.IGzipFile) -> IO[str]:
    return io.TextIOWrapper(
        handle,
        encoding="ascii",
        errors="surrogateescape",
        newline="\n",
    )


class _IGzipFile(isal.igzip.IGzipFile):
    "Wrapper ensuring that passed filehandles are properly closed"

    @override
    def close(self) -> None:
        fileobj = self.fileobj
        super().close()
        if hasattr(fileobj, "close") and callable(fileobj.close):
            fileobj.close()
