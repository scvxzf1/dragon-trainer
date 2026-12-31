"""Task-runner entries for Jetfire kernel generation and acceptance."""

from ._common import PY, run


def cmd_codegen(extra):
    """Use --plan-only or --group sm86_tail. Pass -- --help for all generator flags."""
    if extra and extra[0] == "--":
        extra = extra[1:]
    run([PY, "scripts/quantization/gen_jetfire_kernel.py", *extra])


def cmd_accept(extra):
    """Use --dry-run to inspect the acceptance plan. Pass -- --help for all runner flags."""
    if extra and extra[0] == "--":
        extra = extra[1:]
    run([PY, "scripts/quantization/run_jetfire_accept.py", *extra])
