"""Read-only installation checks. No model downloads or training."""

import argparse
import json
import sys
from importlib import import_module, metadata

from packaging.requirements import Requirement

from . import __version__

_PROVIDERS = {
    "xdem": ("torch",),
    "neuraloperator": ("torch", "neuraloperator"),
    "constitutive": ("torch", "safetensors"),
}


def doctor(*, require=(), probe=False):
    """Inspect this distribution, not unrelated extensions. Only probe on request."""
    dist = metadata.distribution("agentfem-learning")
    deps = [Requirement(item) for item in dist.requires or ()]
    issues = []
    versions = {}
    for name in ("agentfem", "torch", "safetensors", "neuraloperator"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    if dist.version != __version__:
        issues.append("distribution_version_mismatch")
    for dep in deps:
        if dep.name == "agentfem" and (
            not versions[dep.name]
            or not dep.specifier.contains(versions[dep.name], prereleases=True)
        ):
            issues.append("incompatible_core")
    installed = list(metadata.entry_points(group="agentfem.extensions"))
    owned = {e.name: e.value for e in dist.entry_points if e.group == "agentfem.extensions"}
    errors = {}
    devices = None
    if probe:
        for name, version in versions.items():
            if version is None:
                continue
            try:
                module = import_module("neuralop" if name == "neuraloperator" else name)
                if name == "torch":
                    devices = {
                        "cpu": True,
                        "cuda": bool(module.cuda.is_available()),
                        "mps": bool(module.backends.mps.is_available()),
                    }
            except Exception as exc:  # noqa: BLE001 - report broken optional binary imports
                errors[name] = type(exc).__name__
        if "agentfem" in errors:
            issues.append("core_import_failed")
    providers = {}
    for extra, names in _PROVIDERS.items():
        key = "agentfem-learning." + (
            "learned-constitutive" if extra == "constitutive" else extra
        )
        problems = []
        matching = [entry for entry in installed if entry.name == key]
        if len(matching) != 1 or matching[0].value != owned.get(key):
            problems.append("entry_point_missing_or_ambiguous")
        for dep in deps:
            if dep.name in names and (not dep.marker or dep.marker.evaluate({"extra": extra})):
                value = versions[dep.name]
                if not value or not dep.specifier.contains(value):
                    problems.append(str(dep).split(";")[0])
                elif dep.name in errors:
                    problems.append("import_failed:" + dep.name)
        if probe and not problems:
            try:
                extension = matching[0].load()
                if extension.spec.name != key or extension.spec.version != dist.version:
                    problems.append("extension_identity_mismatch")
            except Exception as exc:  # noqa: BLE001 - keep optional providers independent
                problems.append("extension_import_failed:" + type(exc).__name__)
        providers[extra] = {"entry_point": key, "issues": problems}
        if extra in require and problems:
            issues.append(extra)
    return {
        "schema": "agentfem-learning.environment.v1",
        "version": __version__,
        "python": sys.version.split()[0],
        "dependencies": versions,
        "providers": providers,
        "probed": probe,
        "devices": devices,
        "import_errors": errors,
        "issues": issues,
        "ok": not issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["doctor"])
    parser.add_argument(
        "--probe", action="store_true", help="Import runtimes and query hardware."
    )
    parser.add_argument("--require", nargs="+", choices=tuple(_PROVIDERS), default=[])
    args = parser.parse_args()
    report = doctor(require=args.require, probe=args.probe)
    print(json.dumps(report, sort_keys=True, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
