"""Each training script runs as a command; --help exits before any work is done."""

import contextlib
import importlib.machinery
import io
from pathlib import Path
import sys

import pytest

pytest.importorskip("modal")
pytest.importorskip("huggingface_hub")

import arbiter_training

SCRIPTS = ("adjudicate", "audit", "import_traces", "inspect_queue", "merge_review",
           "pilot_labels", "prepare", "prepare_test", "review_packet", "review_queue",
           "review_sheet", "split_cooperbench", "synthetic")


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_entry_point_shows_help(name, monkeypatch):
    # Load with the plain source loader: pytest rewrites prepare_test as if it were a test module.
    path = Path(arbiter_training.__file__).parent / f"{name}.py"
    code = importlib.machinery.SourceFileLoader(f"arbiter_training.{name}", str(path)).get_code(None)
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    with contextlib.redirect_stdout(io.StringIO()) as output, pytest.raises(SystemExit) as stop:
        exec(code, {"__name__": "__main__", "__package__": "arbiter_training", "__file__": str(path)})
    assert stop.value.code == 0
    assert "usage" in output.getvalue().lower()
