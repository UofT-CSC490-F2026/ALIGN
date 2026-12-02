"""The patch tool agents use to edit files inside their containers."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runner.apply_patch import PatchError, apply, main

ROOT = Path(__file__).resolve().parents[2]


def patch_text(*rows):
    return "\n".join(("*** Begin Patch", *rows, "*** End Patch")) + "\n"


class ApplyPatchTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        previous = os.getcwd()
        os.chdir(temporary.name)
        self.addCleanup(os.chdir, previous)
        Path("core.py").write_text("def f():\n    return 1\n\n\ndef g():\n    return 2\n", encoding="utf-8")

    def run_main(self, text):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([], io.StringIO(text))
        return code, out.getvalue(), err.getvalue()

    def test_update_keeps_indentation(self):
        text = patch_text("*** Update File: core.py", "@@", " def f():", "-    return 1", "+    value = 1",
                          "+    return value")
        self.assertEqual(apply(text), ["updated core.py (1 hunk(s))"])
        self.assertTrue(Path("core.py").read_text().startswith("def f():\n    value = 1\n    return value\n"))

    def test_trailing_empty_hunk_does_not_repeat_edit(self):
        path = Path("core.py")
        before = path.read_text()
        text = patch_text("*** Update File: core.py", "@@", " def f():", "+    # added", "@@")
        self.assertEqual(apply(text), ["updated core.py (1 hunk(s))"])
        self.assertEqual(path.read_text(), before.replace("def f():", "def f():\n    # added"))

    def test_begin_marker_alone_has_no_file_sections(self):
        with self.assertRaisesRegex(PatchError, "no file sections found"):
            apply("*** Begin Patch")

    def test_blank_line_before_first_file_header(self):
        apply(patch_text("", "*** Add File: note.txt", "+hello"))
        self.assertEqual(Path("note.txt").read_text(), "hello\n")

    def test_two_hunks_and_blank_context_lines(self):
        text = patch_text("*** Update File: core.py", "@@", "-    return 1", "+    return 10", "",
                          "@@", " def g():", "-    return 2", "+    return 20", "")
        apply(text)
        self.assertIn("return 10", Path("core.py").read_text())
        self.assertIn("return 20", Path("core.py").read_text())

    def test_context_matches_even_with_different_spacing(self):
        apply(patch_text("*** Update File: core.py", "@@", " def g():   ", "-  return 2", "+    return 3"))
        self.assertIn("    return 3", Path("core.py").read_text())

    def test_context_typed_with_the_wrong_indentation_keeps_the_file_indentation(self):
        apply(patch_text("*** Update File: core.py", "@@", " def f():", " return 1", "+    # one"))
        self.assertTrue(Path("core.py").read_text().startswith("def f():\n    return 1\n    # one\n"))
        Path("nested.py").write_text("def f(x):\n    if x:\n        return 1\n", encoding="utf-8")
        apply(patch_text("*** Update File: nested.py", "@@", " if x:", "-        return 1", "+        return 2"))
        self.assertEqual(Path("nested.py").read_text(), "def f(x):\n    if x:\n        return 2\n")

    def test_anchor_after_the_markers_picks_the_right_place(self):
        Path("same.py").write_text("def f():\n    return None\n\n\ndef g():\n    return None\n", encoding="utf-8")
        apply(patch_text("*** Update File: same.py", "@@ def g():", "-    return None", "+    return 1"))
        self.assertEqual(Path("same.py").read_text(), "def f():\n    return None\n\n\ndef g():\n    return 1\n")
        apply(patch_text("*** Update File: same.py", "@@ def g():", "+    # inside g"))
        self.assertIn("def g():\n    # inside g\n    return 1", Path("same.py").read_text())
        Path("cls.py").write_text("class A:\n    def f(self):\n        pass\nclass B:\n    def f(self):\n        pass\n",
                                  encoding="utf-8")
        apply(patch_text("*** Update File: cls.py", "@@ class B:", "@@     def f(self):", "-        pass", "+        return 2"))
        self.assertTrue(Path("cls.py").read_text().endswith("class B:\n    def f(self):\n        return 2\n"))

    def test_a_failing_section_changes_no_file(self):
        before = Path("core.py").read_text()
        code, _, err = self.run_main(patch_text("*** Add File: new.py", "+x = 1",
                                                "*** Update File: core.py", "@@", "-not there"))
        self.assertEqual(code, 1)
        self.assertFalse(Path("new.py").exists())
        self.assertEqual(Path("core.py").read_text(), before)

    def test_a_failed_write_leaves_every_file_as_it_was(self):
        Path("a.py").write_text("a = 1\n", encoding="utf-8")
        real = os.fdopen
        calls = []

        def flaky(handle, *args, **kwargs):
            calls.append(handle)
            if len(calls) == 2:
                os.close(handle)
                raise OSError("No space left on device")
            return real(handle, *args, **kwargs)

        text = patch_text("*** Update File: a.py", "@@", "-a = 1", "+a = 2", "*** Add File: b.py", "+b = 1")
        with patch("runner.apply_patch.os.fdopen", side_effect=flaky):
            code, _, err = self.run_main(text)
        self.assertEqual(code, 1)
        self.assertIn("No space left", err)
        self.assertEqual(Path("a.py").read_text(), "a = 1\n")
        self.assertFalse(Path("b.py").exists())
        self.assertEqual([name for name in os.listdir(".") if name.startswith(".apply_patch-")], [])

    def test_file_permissions_are_kept(self):
        os.chmod("core.py", 0o755)
        apply(patch_text("*** Update File: core.py", "@@", "-    return 1", "+    return 3"))
        self.assertEqual(os.stat("core.py").st_mode & 0o777, 0o755)
        apply(patch_text("*** Add File: fresh.py", "+x"))
        self.assertEqual(os.stat("fresh.py").st_mode & 0o777, 0o644)

    def test_add_then_delete_in_one_patch_leaves_nothing(self):
        apply(patch_text("*** Add File: tmp.py", "+x", "*** Delete File: tmp.py"))
        self.assertFalse(Path("tmp.py").exists())
        code, _, err = self.run_main(patch_text("*** Delete File: core.py", "*** Update File: core.py", "@@", "+x"))
        self.assertEqual(code, 1)
        self.assertIn("file not found", err)
        self.assertTrue(Path("core.py").exists())

    def test_add_and_delete_files(self):
        self.assertEqual(apply(patch_text("*** Add File: pkg/new.py", "+x = 1", "+")), ["added pkg/new.py"])
        self.assertEqual(Path("pkg/new.py").read_text(), "x = 1\n")
        self.assertEqual(apply(patch_text("*** Delete File: pkg/new.py")), ["deleted pkg/new.py"])
        self.assertFalse(Path("pkg/new.py").exists())

    def test_insert_only_hunk_and_several_files_in_one_patch(self):
        text = patch_text("*** Update File: core.py", "@@", "+# header", "*** Add File: notes.txt", "+note")
        self.assertEqual(apply(text), ["updated core.py (1 hunk(s))", "added notes.txt"])
        self.assertTrue(Path("core.py").read_text().startswith("# header\ndef f():"))

    def test_errors_explain_the_format(self):
        cases = (("no markers", "missing '*** Begin Patch'"),
                 (patch_text(), "no file sections"),
                 (patch_text("stray text"), "expected '*** Update File"),
                 (patch_text("*** Update File: missing.py", "@@", "+x"), "file not found"),
                 (patch_text("*** Update File: core.py", "@@", "?bad"), "must start with"),
                 (patch_text("*** Update File: core.py", "@@", "-not in the file"), "could not find"),
                 (patch_text("*** Update File: core.py", "@@ def missing():", "+x"), "could not find the line"),
                 (patch_text("*** Delete File: missing.py"), "missing.py"))
        for text, message in cases:
            with self.subTest(message=message):
                code, _, err = self.run_main(text)
                self.assertEqual(code, 1)
                self.assertIn(message, err)

    def test_reads_a_file_argument_and_prints_what_changed(self):
        Path("change.patch").write_text(patch_text("*** Add File: a.txt", "+hello"), encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["change.patch"]), 0)
        self.assertEqual(out.getvalue(), "added a.txt\n")

    def test_runs_as_a_script_with_stdin(self):
        text = patch_text("*** Add File: b.txt", "+hi")
        with patch.object(sys, "argv", ["apply_patch"]), patch.object(sys, "stdin", io.StringIO(text)), \
             redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            runpy.run_path(str(ROOT / "runner" / "apply_patch.py"), run_name="__main__")
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(Path("b.txt").read_text(), "hi\n")


if __name__ == "__main__":
    unittest.main()
