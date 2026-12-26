"""Validate the interpreter selection before installing application dependencies."""

import sys

import setup_nivasa as setup


def test_streamlit_patch_exception():
    assert not setup.supported((3, 9, 7), True, "cpython")
    assert setup.supported((3, 9, 25), True, "cpython")
    assert setup.supported((3, 12, 10), True, "cpython")


def test_unsupported_architecture_and_versions():
    assert not setup.supported((3, 12, 10), False, "cpython")
    assert not setup.supported((3, 13, 0), True, "cpython")
    assert not setup.supported((3, 8, 10), True, "cpython")
    assert not setup.supported((3, 11, 0), True, "pypy")


def test_active_interpreter_and_missing_file(tmp_path):
    assert setup.probe([sys.executable])
    assert not setup.probe([str(tmp_path / "not a python.exe")])


def test_windows_prefers_312_when_available(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(setup, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(setup.shutil, "which", lambda name: "C:/Windows/py.exe")
    monkeypatch.setattr(setup, "probe", lambda cmd: cmd == ["py", "-3.12"])
    assert setup.local_python() == ["py", "-3.12"]


def test_fallback_for_unsupported_runtime(monkeypatch):
    monkeypatch.setattr(setup, "probe", lambda cmd: False)
    assert setup.local_python() is None
