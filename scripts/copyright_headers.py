# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Maintain fixed project notices without consulting Git history or the clock."""

import re
import sys
from pathlib import Path

NOTICE = "Copyright Motphys Technology Co., Ltd. 2025"
SPDX = "SPDX-License-Identifier: Apache-2.0"
PREAMBLE = re.compile(
    rb"(?:\xef\xbb\xbf)?"  # UTF-8 BOM
    rb"(?:#!.*\n)?"  # Shebang
    rb"(?:#.*?coding[:=].*\n|# syntax=.*\n(?:\r?\n)?|<\?xml .*\?>\r?\n)?"  # Python, Docker or XML directive
)


def header_for(path: Path) -> str:
    if path.name == "LICENSE":
        return NOTICE
    if path.suffix in {".js", ".css"}:
        return f"/**\n * {NOTICE}\n * {SPDX}\n */"
    if path.suffix == ".xml":
        return f"<!-- {NOTICE}\n     {SPDX} -->"
    prefix = "//" if path.suffix in {".c", ".cc", ".cpp", ".h", ".hpp"} else "#"
    return f"{prefix} {NOTICE}\n{prefix} {SPDX}"


def update(path: Path) -> bool:
    data = path.read_bytes()
    offset = PREAMBLE.match(data).end()
    body = data[offset:]
    # XML assets are exempt unless they already carry a project notice.
    if path.suffix == ".xml" and not body.startswith(b"<!-- Copyright Motphys Technology Co., Ltd. "):
        return True

    newline = b"\r\n" if b"\r\n" in data else b"\n"
    header = header_for(path).encode().replace(b"\n", newline)
    if body == header or body.startswith(header + newline):
        return True

    # Existing notices and license texts require review. Only insert missing source headers.
    first_lines = body.split(b"\n", 3)[:3]
    if path.name == "LICENSE" or any(
        b"Copyright" in line or b"SPDX-License-Identifier" in line for line in first_lines
    ):
        print(f"{path}: expected the fixed 2025 Motphys notice, check attribution and license", file=sys.stderr)
        return False

    path.write_bytes(data[:offset] + header + newline * 2 + body)
    return True


if __name__ == "__main__":
    failures = [name for name in sys.argv[1:] if not update(Path(name))]
    sys.exit(bool(failures))
