"""Entry point: `expansion-signals <subcommand> [args]` runs `expansion_signals/<subcommand>.py`'s main(argv).

Later branches add a subcommand by adding a module; none of them edits this file.
"""

from __future__ import annotations

import importlib
import re
import sys


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or not re.fullmatch(r"[a-z_]+", args[0]) or args[0] == "run":
        print("usage: expansion-signals <subcommand> [args]", file=sys.stderr)
        return 2
    module_name = f"expansion_signals.{args[0]}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        print(f"expansion-signals: no subcommand named {args[0]!r}", file=sys.stderr)
        return 2
    return module.main(args[1:]) or 0


if __name__ == "__main__":
    raise SystemExit(main())
