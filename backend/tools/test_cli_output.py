import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"


def _cli_statements():
    tree = ast.parse(MAIN_PATH.read_text(encoding="utf-8"))
    guard = next(
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
    )
    return ast.Module(body=guard.body, type_ignores=[])


class FakeSubtitleRemover:
    def __init__(self, path):
        self.video_path = path
        self.sub_areas = []
        self.video_out_path = str(
            Path(path).with_name(Path(path).stem + "_no_sub.mp4")
        )
        self.ran = False

    def append_output(self, message):
        pass

    def run(self):
        self.ran = True


def _run_cli(monkeypatch, argv):
    namespace = {
        "__name__": "__main__",
        "__file__": str(MAIN_PATH),
        "config": SimpleNamespace(
            set=lambda *args, **kwargs: None,
            interface=SimpleNamespace(value="en"),
            inpaintMode=SimpleNamespace(value=None),
        ),
        "tr": SimpleNamespace(read=lambda *args, **kwargs: None),
        "multiprocessing": SimpleNamespace(set_start_method=lambda method: None),
        "os": os,
        "SubtitleRemover": FakeSubtitleRemover,
        "is_video_or_image": lambda path: True,
        "exit": lambda code=0: (_ for _ in ()).throw(SystemExit(code)),
    }
    monkeypatch.setattr(sys, "argv", ["main.py", *argv])
    exec(compile(_cli_statements(), str(MAIN_PATH), "exec"), namespace)
    return namespace["sr"]


def test_cli_without_output_keeps_default_output_path(monkeypatch, tmp_path):
    input_path = tmp_path / "sample.mp4"
    input_path.write_bytes(b"")

    remover = _run_cli(monkeypatch, ["-i", str(input_path)])

    assert remover.video_out_path == str(
        input_path.with_name("sample_no_sub.mp4")
    )
    assert remover.ran



def test_cli_with_explicit_output_uses_it(monkeypatch, tmp_path):
    input_path = tmp_path / "sample.mp4"
    input_path.write_bytes(b"")
    output_path = tmp_path / "custom" / "out.mp4"

    remover = _run_cli(
        monkeypatch, ["-i", str(input_path), "-o", str(output_path)]
    )

    assert remover.video_out_path == str(output_path)
    assert remover.ran
