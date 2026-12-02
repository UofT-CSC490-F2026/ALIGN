#!/usr/bin/env python3
"""Apply a patch in the '*** Begin Patch' format; the edit tool installed in the agents' task images.

Agents that inserted code with sed broke Python indentation, so the images ship this tool.
It reads the patch from a file argument or from stdin.
"""
import os
import shutil
import sys
import tempfile

FORMAT = "*** Begin Patch\n*** Update File: path\n@@\n context\n-old line\n+new line\n*** End Patch"
HEADERS = ("*** Update File", "*** Add File", "*** Delete File")


class PatchError(ValueError):
    pass


def find(lines, block, start, wrap=True):
    """Where block occurs from start (then from the top, if wrap): exact lines, then ignoring trailing, then all spacing."""
    if not block:
        return start
    order = [*range(start, len(lines) - len(block) + 1), *(range(0, start) if wrap else ())]
    for normalize in (lambda line: line, str.rstrip, str.strip):
        target = [normalize(line) for line in block]
        for begin in order:
            if [normalize(line) for line in lines[begin:begin + len(block)]] == target:
                return begin
    return -1


def hunks(body):
    """Split a file section into (anchors, lines). Text after @@, such as `@@ def g():`, names a line the hunk follows."""
    groups, anchors, current = [], [], []
    for line in body:
        if line.startswith("@@"):
            if current:
                groups.append((anchors, current))
                anchors, current = [], []
            if line[2:].strip():
                anchors.append(line[2:].strip())
        else:
            current.append(line)
    if current:
        groups.append((anchors, current))
    return groups


def updated(path, text, body):
    """Return the file text with every hunk applied, and the number of hunks."""
    lines = text.split("\n")
    groups = hunks(body)
    position = 0
    for number, (anchors, hunk) in enumerate(groups, 1):
        steps = []
        for line in hunk:
            if line == "":
                # A bare empty line inside a hunk is an empty context line.
                steps.append((" ", ""))
            elif line[0] in " -+":
                steps.append((line[0], line[1:]))
            else:
                raise PatchError(f"{path}: hunk {number}: every line must start with ' ', '-' or '+': {line[:60]!r}")
        while steps and steps[-1] == (" ", ""):
            steps.pop()
        start, wrap = position, True
        for anchor in anchors:
            found = find(lines, [anchor], start, wrap)
            if found < 0:
                raise PatchError(f"{path}: hunk {number}: could not find the line {anchor!r}")
            start, wrap = found + 1, False
        old = [text for kind, text in steps if kind != "+"]
        at = find(lines, old, start, wrap)
        if at < 0:
            raise PatchError(f"{path}: hunk {number}: could not find these lines in the file:\n" + "\n".join(old[:8]))
        # Context lines keep the file's own text, so a context line typed with the wrong
        # indentation (matched by the whitespace fallback) cannot re-indent the file.
        new, cursor = [], at
        for kind, text in steps:
            if kind == " ":
                new.append(lines[cursor])
                cursor += 1
            elif kind == "-":
                cursor += 1
            else:
                new.append(text)
        lines[at:at + len(old)] = new
        position = at + len(new)
    return "\n".join(lines), len(groups)


def sections(text):
    rows = text.split("\n")
    stripped = [row.strip() for row in rows]
    if "*** Begin Patch" not in stripped:
        raise PatchError("missing '*** Begin Patch' line. Format:\n" + FORMAT)
    found, header, body = [], None, []
    for row in rows[stripped.index("*** Begin Patch") + 1:]:
        if row.strip() == "*** End Patch":
            break
        if row.startswith("*** ") and ":" in row and row.split(":")[0] in HEADERS:
            if header:
                found.append((header, body))
            header, body = row, []
        elif header is None:
            if row.strip():
                raise PatchError("expected '*** Update File: path', '*** Add File: path' or '*** Delete File: path'")
        else:
            body.append(row)
    if header:
        found.append((header, body))
    if not found:
        raise PatchError("no file sections found")
    return found


def apply(text):
    """Apply every file section; a patch that does not apply, or a file that cannot be written, changes nothing.

    New contents are first written to temporary files next to their targets, then renamed over them.
    Each rename is atomic; together they are not one transaction, but renames do not need free space.
    """
    staged, messages = {}, []

    def current(path):
        if path in staged and staged[path] is not None:
            return staged[path]
        if path in staged or not os.path.exists(path):
            raise PatchError(f"file not found: {path}")
        with open(path, encoding="utf-8") as stream:
            return stream.read()

    for header, body in sections(text):
        kind, path = header.split(":", 1)
        path = path.strip()
        if kind == "*** Add File":
            staged[path] = "\n".join(line[1:] if line.startswith("+") else line for line in body).rstrip("\n") + "\n"
            messages.append(f"added {path}")
        elif kind == "*** Delete File":
            current(path)
            staged[path] = None
            messages.append(f"deleted {path}")
        else:
            staged[path], count = updated(path, current(path), body)
            messages.append(f"updated {path} ({count} hunk(s))")
    temporary = {}
    try:
        for path, content in staged.items():
            if content is None:
                continue
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            handle, temporary[path] = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".apply_patch-")
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(content)
    except OSError:
        for temp in temporary.values():
            os.remove(temp)
        raise
    for path, temp in temporary.items():
        if os.path.exists(path):
            shutil.copymode(path, temp)
        else:
            os.chmod(temp, 0o644)
        os.replace(temp, path)
    for path, content in staged.items():
        if content is None and os.path.exists(path):
            os.remove(path)
    return messages


def main(argv=None, stdin=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv:
            with open(argv[0], encoding="utf-8") as stream:
                text = stream.read()
        else:
            text = (stdin or sys.stdin).read()
        for message in apply(text):
            print(message)
    except (PatchError, OSError) as error:
        print("apply_patch error: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
