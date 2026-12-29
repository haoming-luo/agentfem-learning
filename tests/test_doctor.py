import json
import subprocess
import sys
from pathlib import Path

from agentfem_learning import __main__ as cli


def test_material_review_needs_no_mechanics_runtime():
    script = Path(__file__).resolve().parents[1] / "examples/history_selection.py"
    code = """
import runpy,sys
class Deny:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','ufl','mpi4py','dolfinx','petsc4py'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Deny())
runpy.run_path(sys.argv[1], run_name="__main__")
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(script)], check=True)


def test_default_is_metadata_only():
    cmd = "import sys,json; from agentfem_learning.__main__ import doctor; print(json.dumps(doctor())); assert 'torch' not in sys.modules"
    report = json.loads(subprocess.check_output([sys.executable, "-I", "-c", cmd]))
    assert report["devices"] is None
    assert report["ok"]


def test_missing_optional_runtime(monkeypatch):
    version = cli.metadata.version

    def without_torch(name):
        if name == "torch":
            raise cli.metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(cli.metadata, "version", without_torch)
    assert cli.doctor()["ok"]
    required = cli.doctor(require=["constitutive"])
    assert required["issues"] == ["constitutive"]
    assert "torch" in required["providers"]["constitutive"]["issues"][0]


def test_ambiguous_provider_refused_before_loading(monkeypatch):
    entries = list(cli.metadata.entry_points(group="agentfem.extensions"))
    monkeypatch.setattr(cli.metadata, "entry_points", lambda **kw: entries + entries)
    report = cli.doctor(require=["xdem"])
    assert not report["ok"]
    assert "entry_point_missing_or_ambiguous" in report["providers"]["xdem"]["issues"]
