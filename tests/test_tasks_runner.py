from __future__ import annotations

import os
import sys

import pytest

import tasks


def test_tasks_main_prints_global_help_without_command(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["tasks.py"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "Usage: python tasks.py <command> [extra args...]" in out
    assert "Commands:" in out


def test_tasks_main_prints_global_help(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["tasks.py", "--help"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "Usage: python tasks.py <command> [extra args...]" in out
    assert "type-check" in out


def test_tasks_main_lists_layered_test_commands(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["tasks.py", "--help"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    out = capsys.readouterr().out
    assert exc.value.code == 0
    for command in (
        "test-core",
        "test-integration",
        "test-hardware",
        "test-experimental",
        "test-all",
    ):
        assert command in out


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            tasks.utilities.cmd_test_core,
            ["-m", tasks.utilities.CORE_TEST_MARKERS],
        ),
        (
            tasks.utilities.cmd_test_integration,
            ["-m", tasks.utilities.INTEGRATION_TEST_MARKERS],
        ),
        (
            tasks.utilities.cmd_test_hardware,
            ["-m", tasks.utilities.HARDWARE_TEST_MARKERS],
        ),
        (
            tasks.utilities.cmd_test_experimental,
            ["-m", tasks.utilities.EXPERIMENTAL_TEST_MARKERS],
        ),
    ],
)
def test_layered_test_commands_forward_marker_and_extra_args(
    monkeypatch,
    command,
    expected,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(tasks.utilities, "run", lambda value: commands.append(value))

    command(["--maxfail=1"])

    assert commands == [
        [
            tasks.utilities.PY,
            "-m",
            "pytest",
            "-q",
            *expected,
            "tests/",
            "--maxfail=1",
        ]
    ]


@pytest.mark.parametrize(
    "command",
    [tasks.utilities.cmd_test_unit, tasks.utilities.cmd_test_all],
)
def test_full_test_commands_keep_legacy_discovery_and_extra_args(
    monkeypatch,
    command,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(tasks.utilities, "run", lambda value: commands.append(value))

    command(["--collect-only"])

    assert commands == [
        [
            tasks.utilities.PY,
            "-m",
            "pytest",
            "-q",
            "tests/",
            "--collect-only",
        ]
    ]


@pytest.mark.parametrize(
    "command",
    [
        tasks.utilities.cmd_test_unit,
        tasks.utilities.cmd_test_core,
        tasks.utilities.cmd_test_integration,
        tasks.utilities.cmd_test_hardware,
        tasks.utilities.cmd_test_experimental,
        tasks.utilities.cmd_test_all,
    ],
)
def test_test_commands_strip_forwarding_separator(monkeypatch, command) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(tasks.utilities, "run", lambda value: commands.append(value))

    command(["--", "--collect-only"])

    assert commands[0][-1] == "--collect-only"
    assert "--" not in commands[0]


@pytest.mark.parametrize(
    "command",
    [
        tasks.utilities.cmd_test_backend_smoke,
        tasks.utilities.cmd_test_fast,
        tasks.utilities.cmd_test_focused,
    ],
)
def test_additional_test_commands_strip_forwarding_separator(monkeypatch, command) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(tasks.utilities, "run", lambda value: commands.append(value))

    command(["--", "--collect-only"])

    assert commands[0][-1] == "--collect-only"
    assert "--" not in commands[0]


def test_tasks_main_rejects_unknown_command(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["tasks.py", "nope"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert "Unknown command: nope" in err


def test_tasks_main_prints_subcommand_help(monkeypatch, capsys) -> None:
    def fake_command(_extra: list[str]) -> None:
        """Detailed fake help."""

    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(sys, "argv", ["tasks.py", "fake", "--help"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "python tasks.py fake -- Fake command" in out
    assert "Detailed fake help." in out


def test_tasks_main_prints_subcommand_help_without_docstring(monkeypatch, capsys) -> None:
    def fake_command(_extra: list[str]) -> None:
        return None

    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(sys, "argv", ["tasks.py", "fake", "--help"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "python tasks.py fake -- Fake command" in out
    assert "(no detailed help available)" in out


def test_tasks_main_applies_inline_env_and_forwards_remaining_args(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_command(extra: list[str]) -> None:
        calls.append(extra)

    monkeypatch.delenv("ANIMA_TASKS_TEST_FLAG", raising=False)
    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(
        sys,
        "argv",
        ["tasks.py", "fake", "ANIMA_TASKS_TEST_FLAG=ok", "--flag"],
    )

    tasks.main()

    assert os.environ["ANIMA_TASKS_TEST_FLAG"] == "ok"
    assert calls == [["--flag"]]


def test_tasks_main_preserves_equals_inside_inline_env_value(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_command(extra: list[str]) -> None:
        calls.append(extra)

    monkeypatch.delenv("ANIMA_TASKS_TEST_TOKEN", raising=False)
    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(
        sys,
        "argv",
        ["tasks.py", "fake", "ANIMA_TASKS_TEST_TOKEN=a=b=c", "--flag"],
    )

    tasks.main()

    assert os.environ["ANIMA_TASKS_TEST_TOKEN"] == "a=b=c"
    assert calls == [["--flag"]]


def test_tasks_main_unknown_command_does_not_apply_inline_env(monkeypatch, capsys) -> None:
    monkeypatch.delenv("ANIMA_TASKS_UNKNOWN", raising=False)
    monkeypatch.setattr(sys, "argv", ["tasks.py", "nope", "ANIMA_TASKS_UNKNOWN=set"])

    with pytest.raises(SystemExit) as exc:
        tasks.main()

    err = capsys.readouterr().err
    assert exc.value.code == 1
    assert "Unknown command: nope" in err
    assert "ANIMA_TASKS_UNKNOWN" not in os.environ


def test_tasks_main_type_check_strips_separator_before_pyright(monkeypatch) -> None:
    commands: list[list[str]] = []

    monkeypatch.setattr(tasks.utilities.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(tasks.utilities, "run", lambda command: commands.append(command))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tasks.py",
            "type-check",
            "--",
            "--warnings",
            "web/services/config/common.py",
        ],
    )

    tasks.main()

    assert commands == [
        [
            tasks.utilities.PY,
            "-m",
            "pyright",
            "--warnings",
            "web/services/config/common.py",
        ]
    ]


def test_tasks_main_forwards_type_check_separator_and_targets(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_type_check(extra: list[str]) -> None:
        calls.append(extra)

    monkeypatch.setattr(
        tasks,
        "COMMANDS",
        {"type-check": (fake_type_check, "Run the configured pyright pilot gate.")},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tasks.py",
            "type-check",
            "--",
            "--warnings",
            "web/services/config/common.py",
        ],
    )

    tasks.main()

    assert calls == [["--", "--warnings", "web/services/config/common.py"]]


def test_tasks_main_forwards_invalid_inline_env_tokens(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_command(extra: list[str]) -> None:
        calls.append(extra)

    monkeypatch.delenv("BAD-NAME", raising=False)
    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(sys, "argv", ["tasks.py", "fake", "BAD-NAME=value"])

    tasks.main()

    assert "BAD-NAME" not in os.environ
    assert calls == [["BAD-NAME=value"]]


def test_tasks_main_forwards_non_uppercase_inline_env_tokens(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_command(extra: list[str]) -> None:
        calls.append(extra)

    for key in ("method", "Mixed_KEY", "1BAD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(tasks, "COMMANDS", {"fake": (fake_command, "Fake command")})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tasks.py",
            "fake",
            "method=lora",
            "Mixed_KEY=value",
            "1BAD=value",
        ],
    )

    tasks.main()

    assert "method" not in os.environ
    assert "Mixed_KEY" not in os.environ
    assert "1BAD" not in os.environ
    assert calls == [["method=lora", "Mixed_KEY=value", "1BAD=value"]]


def test_tasks_main_lists_convert_qtip_and_forwards_flags(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["tasks.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        tasks.main()
    assert exc.value.code == 0
    assert "convert-qtip" in capsys.readouterr().out

    commands: list[list[str]] = []
    monkeypatch.setattr(tasks.utilities, "run", lambda value: commands.append(value))
    tasks.utilities.cmd_convert_qtip(["--", "--family", "krea2_raw", "--plan-only"])
    tasks.utilities.cmd_convert_qtip(["--verify-only", "--output", "model.safetensors"])
    assert commands == [
        [
            tasks.utilities.PY,
            "scripts/quantization/convert_qtip_1mad.py",
            "--family",
            "krea2_raw",
            "--plan-only",
        ],
        [
            tasks.utilities.PY,
            "scripts/quantization/convert_qtip_1mad.py",
            "--verify-only",
            "--output",
            "model.safetensors",
        ],
    ]
