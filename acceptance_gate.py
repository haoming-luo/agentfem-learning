"""Prove that an installed companion provider extends AgentFEM cleanly.

This gate consumes the manifest produced by the public reference example.  It
does not retrain the neural field: CI first executes the ordinary user-facing
workflow, then this script verifies package discovery, provider identity,
AgentFEM's common result contract, and artifact integrity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from importlib import metadata
from pathlib import Path
from sys import modules
from zipfile import BadZipFile, ZipFile

EXTENSION = "agentfem-learning.xdem"
PROVIDER_BY_METHOD = {
    "extended_deep_energy_reference": "xdem_reference_neural_field",
    "extended_deep_energy_vector_reference": "xdem_vector_lefm_neural_field",
    "finite_domain_xdem_d": "xdem_finite_domain_lefm_neural_field",
}
EXPECTED_PROVIDERS = frozenset(PROVIDER_BY_METHOD.values())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_archive(name: str) -> tuple[str | None, str]:
    """Verify the imported package root and read the installer's archive digest."""
    distribution = metadata.distribution(name)
    package = name.replace("-", "_")
    root = Path(distribution.locate_file("")).resolve()
    if Path(modules[package].__file__).resolve() != root / package / "__init__.py":
        return None, "imported package differs from installed distribution"
    direct_url = distribution.read_text("direct_url.json")
    if not direct_url:
        return None, "no direct wheel installation record"
    record = json.loads(direct_url)
    if not record.get("url", "").endswith(".whl"):
        return None, "not a direct wheel installation"
    archive = record.get("archive_info", {})
    digest = archive.get("hashes", {}).get("sha256")
    if not digest and archive.get("hash", "").startswith("sha256="):
        digest = archive["hash"].split("=", 1)[1]
    return digest, str(root)


def _package_matches_wheel(name: str, wheel: Path, root: Path) -> bool:
    """Compare installed package files, not just the installer's historical receipt."""
    package = name.replace("-", "_")
    directory = root / package
    try:
        with ZipFile(wheel) as archive:
            files = [
                member
                for member in archive.namelist()
                if member.startswith(package + "/") and not member.endswith("/")
            ]
            actual = {
                p.relative_to(root).as_posix()
                for p in directory.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            }
            if not files or len(files) != len(actual) or set(files) != actual:
                return False
            return all(
                not (root / member).is_symlink()
                and _sha256(root / member) == hashlib.sha256(archive.read(member)).hexdigest()
                for member in files
            )
    except (BadZipFile, OSError):
        return False


def _extension_entry_point():
    matches = tuple(
        item
        for item in metadata.entry_points(group="agentfem.extensions")
        if item.name == EXTENSION
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one installed {EXTENSION!r} entry point, found {len(matches)}."
        )
    return matches[0]


def _rebuild_tips(problem, details):
    from agentfem_learning.neural_fields.xdem.verification import _rebuild_tips as rebuild

    return rebuild(problem, details)


def _finite_domain_checks(manifest):
    from agentfem_learning.neural_fields.xdem.verification import _check_finite_domain_record

    return _check_finite_domain_record(manifest)


def evaluate(
    result_manifest: Path,
    *,
    require_installed_wheels: bool = True,
    core_wheel: Path | None = None,
    extension_wheel: Path | None = None,
    core_commit: str | None = None,
    companion_commit: str | None = None,
) -> dict[str, object]:
    """Evaluate one installed extension workflow and return stable evidence."""

    from agentfem import __version__ as agentfem_version
    from agentfem import extensions, provenance
    from agentfem.step_providers import step_providers

    manifest_path = Path(result_manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry_point = _extension_entry_point()
    extension = entry_point.load()
    before = {item.name for item in step_providers()}
    extensions.load_extension(EXTENSION)
    after = {item.name for item in step_providers()}

    expected_providers = EXPECTED_PROVIDERS
    installed = {}
    installed_ok = True
    for distribution_name, candidate in (
        ("agentfem", core_wheel),
        ("agentfem-learning", extension_wheel),
    ):
        digest, location = _installed_archive(distribution_name)
        receipt_ok = bool(
            digest and candidate and Path(candidate).is_file() and digest == _sha256(candidate)
        )
        contents_match = (
            _package_matches_wheel(distribution_name, Path(candidate), Path(location))
            if receipt_ok
            else None
        )
        ok = receipt_ok and contents_match is True
        installed[distribution_name] = {
            "wheel_installed": ok,
            "receipt_matches": receipt_ok,
            "package_files_match": contents_match,
            "location": location if digest else None,
            "receipt_status": (
                "verified" if ok else "mismatch" if receipt_ok or (digest and candidate)
                else "not_checked" if digest else location
            ),
            "archive_sha256": digest,
        }
        installed_ok = installed_ok and ok

    core_wheel_path = None if core_wheel is None else Path(core_wheel).resolve()
    extension_wheel_path = None if extension_wheel is None else Path(extension_wheel).resolve()
    candidate_files_ok = bool(
        core_wheel_path is not None
        and core_wheel_path.is_file()
        and extension_wheel_path is not None
        and extension_wheel_path.is_file()
    )

    verification = provenance.verify_manifest(manifest_path)
    gaps = []
    if require_installed_wheels and not installed_ok:
        gaps.append(
            "imports, package files and installer hashes must match the retained wheels"
        )
    if require_installed_wheels and not candidate_files_ok:
        gaps.append("exact core and companion wheel candidates must be retained")
    if require_installed_wheels and not all(
        re.fullmatch(r"[0-9a-fA-F]{40}", ref or "") for ref in (core_commit, companion_commit)
    ):
        gaps.append("core and companion full source commits must be recorded")
    missing_providers = expected_providers - after
    if missing_providers:
        gaps.append(
            "extension did not register its declared Step providers: "
            f"{tuple(sorted(missing_providers))}"
        )
    unexpected = (after - before) - expected_providers
    if unexpected:
        gaps.append(
            "extension registration changed an unexpected provider set: "
            f"{tuple(sorted(unexpected))}"
        )
    result_gaps = []
    if manifest.get("metadata", {}).get("provider") != EXTENSION:
        result_gaps.append("result manifest does not identify the installed extension")
    if (
        manifest.get("status") != "completed"
        or manifest.get("trust_level") != "verified"
        or manifest.get("verification", {}).get("acceptable") is not True
    ):
        result_gaps.append("reference SimulationResult is not verified")
    if not verification.verified:
        result_gaps.append("result manifest or its artifacts fail integrity verification")

    method = manifest.get("metadata", {}).get("method")
    if method == "finite_domain_xdem_d":
        try:
            _finite_domain_checks(manifest)
        except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
            result_gaps.append(f"invalid finite-domain evidence: {exc}")
    selected_provider = PROVIDER_BY_METHOD.get(method)
    if selected_provider is None:
        result_gaps.append("unrecognized reference method")
    gaps.extend(result_gaps)
    passed = not gaps
    return {
        "schema": "agentfem.extension-acceptance",
        "schema_version": "0.1.0",
        "status": "passed" if passed else "failed",
        "extension": extension.spec.name,
        "extension_version": extension.spec.version,
        "entry_point": entry_point.value,
        "installed_wheel": installed_ok,
        "acceptance_scope": "release" if require_installed_wheels else "runtime",
        "core_modified": (
            None
            if installed["agentfem"]["package_files_match"] is None
            else not installed["agentfem"]["package_files_match"]
        ),
        "simulation_result": "failed" if result_gaps else "passed",
        "agentfem_version": agentfem_version,
        "core_commit": core_commit,
        "companion_commit": companion_commit,
        "core_wheel_sha256": (
            _sha256(core_wheel_path)
            if core_wheel_path is not None and core_wheel_path.is_file()
            else None
        ),
        "extension_wheel_sha256": (
            _sha256(extension_wheel_path)
            if extension_wheel_path is not None and extension_wheel_path.is_file()
            else None
        ),
        "ci_run_url": (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
            if all(
                name in os.environ
                for name in (
                    "GITHUB_SERVER_URL",
                    "GITHUB_REPOSITORY",
                    "GITHUB_RUN_ID",
                )
            )
            else None
        ),
        "provider": selected_provider,
        "providers": tuple(sorted(expected_providers)),
        "result_manifest": str(manifest_path),
        "result_trust_level": manifest.get("trust_level"),
        "artifact_integrity": verification.verified,
        "installations": installed,
        "gaps": gaps,
    }


def _write(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_manifest", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--core-wheel", type=Path)
    parser.add_argument("--extension-wheel", type=Path)
    parser.add_argument("--core-commit")
    parser.add_argument("--companion-commit")
    parser.add_argument(
        "--allow-source-install",
        "--runtime-only",
        action="store_true",
        help="Check runtime behaviour only; this does not prove release wheel identity.",
    )
    options = parser.parse_args()
    report = evaluate(
        options.result_manifest,
        require_installed_wheels=not options.allow_source_install,
        core_wheel=options.core_wheel,
        extension_wheel=options.extension_wheel,
        core_commit=options.core_commit,
        companion_commit=options.companion_commit,
    )
    if options.report is not None:
        _write(options.report, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
