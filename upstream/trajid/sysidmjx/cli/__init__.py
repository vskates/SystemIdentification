"""Unified `sysid` command-line interface."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from sysidmjx.config.registry import available_tasks

_SUBCOMMANDS = {
    "tasks": "List registered built-in tasks",
    "fit": "Run system identification (--task or --config)",
    "view": "Interactive MuJoCo viewer (replay or dataset inspection)",
    "render": "Render 1080p report or 2-panel comparison videos",
    "plot": "Evaluate trajectories and generate plots + metrics.csv",
    "export": "Export identified MuJoCo XML and portable actuator parameters",
    "prep": "Preprocess CSV trajectories (resample, filter, inverse-dynamics)",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        parser = argparse.ArgumentParser(
            prog="sysid",
            description="MJX System Identification — unified CLI for single motors and articulated robots.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="Subcommands:\n"
            + "\n".join(f"  {cmd:8s} {desc}" for cmd, desc in _SUBCOMMANDS.items())
            + "\n\nRun `sysid <subcommand> --help` for subcommand options.",
        )
        parser.print_help()
        return 0

    cmd, rest = args[0], args[1:]
    if cmd == "tasks":
        for key in available_tasks():
            print(key)
        return 0
    if cmd == "fit":
        from sysidmjx.cli.optimize import main as fit_main

        return fit_main(rest)
    if cmd == "view":
        from sysidmjx.viz.viewer import main as view_main

        return view_main(rest)
    if cmd == "render":
        from sysidmjx.viz.video import main as render_main

        return render_main(rest)
    if cmd == "plot":
        from sysidmjx.viz.plots import main as plot_main

        return plot_main(rest)
    if cmd == "export":
        from sysidmjx.export import main as export_main

        return export_main(rest)
    if cmd == "prep":
        from sysidmjx.data.prep import main as prep_main

        return prep_main(rest)

    print(f"Unknown subcommand: {cmd!r}. Expected one of: {', '.join(_SUBCOMMANDS)}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
