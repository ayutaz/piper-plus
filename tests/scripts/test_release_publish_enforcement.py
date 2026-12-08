"""Execute release shell steps: failed/missing publications must fail the job."""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]


def workflow(name):
    return yaml.load(
        (ROOT / ".github/workflows" / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def step(name, job, title):
    return next(
        s for s in workflow(name)["jobs"][job]["steps"] if s.get("name") == title
    )


@pytest.mark.parametrize(
    "title", ["Verify crates.io metadata", "Verify SLSA attestation"]
)
def test_crates_requests_include_contact_user_agent(tmp_path, title):
    config = workflow("release-verify.yml")["jobs"]["verify-crates"]
    user_agent = (
        config["env"]
        .get("CRATES_USER_AGENT", "")
        .replace("${{ github.repository }}", "ayutaz/piper-plus")
    )
    curl = r"""
    identified=0
    output=
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --user-agent|-A)
          shift
          case "$1" in *https://github.com/ayutaz/piper-plus*) identified=1 ;; esac
          ;;
        -o) shift; output="$1" ;;
      esac
      shift
    done
    [ "$identified" = 1 ] || exit 22
    printf '{"version":{"num":"0.8.0"}}' > "$output"
    printf 200
    """
    result = shell(
        tmp_path,
        step("release-verify.yml", "verify-crates", title)["run"],
        stubs={"curl": curl, "python3": "echo 0.8.0", "gh": "exit 0"},
        env={"CRATES_USER_AGENT": user_agent},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def shell(tmp_path, script, stubs=None, env=None):
    commands = tmp_path / "commands"
    commands.mkdir(exist_ok=True)
    for name, body in (stubs or {}).items():
        executable = commands / name
        executable.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        executable.chmod(0o755)
    bash = (
        str(
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "Git/bin/bash.exe"
        )
        if os.name == "nt"
        else shutil.which("bash")
    )
    posix_path = commands.as_posix()
    # "C:/..." on Windows: Git Bash and the Windows python3 the steps call
    # both open it, while "/c/..." works only in bash.
    scratch = tmp_path.as_posix()
    if os.name == "nt":
        posix_path = "/" + posix_path[0].lower() + posix_path[2:]
    script = re.sub(r"\$\{\{.*?\}\}", "0.8.0", script)
    script = script.replace("/tmp/", scratch + "/")
    return subprocess.run(
        [bash, "-c", f'export PATH="{posix_path}:$PATH"\n' + script],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_ENV": str(tmp_path / "env"), **(env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "job,title,stubs",
    [
        ("verify-npm", "Verify provenance on npm registry", {"npm": "exit 1"}),
        ("verify-npm", "Verify SLSA attestation via gh CLI", {"npm": "exit 1"}),
        ("verify-crates", "Verify crates.io metadata", {"curl": "printf 404"}),
        ("verify-nuget", "Download + verify NuGet packages", {"curl": "printf 404"}),
        (
            "verify-maven",
            "Verify Maven Central availability + SLSA",
            {"curl": "printf 404"},
        ),
    ],
)
def test_missing_published_package_fails(tmp_path, job, title, stubs):
    script = step("release-verify.yml", job, title)["run"]
    # Keep the npm registry wait short; the real default waits ~20 minutes.
    env = {"NPM_VIEW_ATTEMPTS": "2", "NPM_VIEW_DELAY": "0"}
    result = shell(tmp_path, script, stubs, env)
    assert result.returncode != 0, result.stdout + result.stderr


NPM_MANIFEST = (
    '{"version": "0.8.0", "dist": {"attestations": '
    '{"url": "https://registry.npmjs.org/-/npm/v1/attestations/piper-plus@0.8.0"}}}'
)


def test_npm_verify_waits_for_registry_propagation(tmp_path):
    """npm view 404s for a few minutes after publish (#834); retry, then pass."""
    npm = (
        'n=$(cat npm-calls 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > npm-calls\n'
        '[ "$n" -ge 3 ] || exit 1\n'
        f"printf '%s' '{NPM_MANIFEST}'"
    )
    script = step("release-verify.yml", "verify-npm", "Verify provenance on npm registry")[
        "run"
    ]
    result = shell(
        tmp_path, script, {"npm": npm}, {"NPM_VIEW_ATTEMPTS": "5", "NPM_VIEW_DELAY": "0"}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "npm-calls").read_text().strip() == "3"


def test_npm_verify_waits_as_long_as_the_nuget_check():
    """The default wait covers the same ~20 minutes as the NuGet download."""
    script = step("release-verify.yml", "verify-npm", "Verify provenance on npm registry")[
        "run"
    ]
    attempts = int(re.search(r"NPM_VIEW_ATTEMPTS:-(\d+)", script).group(1))
    delay = int(re.search(r"NPM_VIEW_DELAY:-(\d+)", script).group(1))
    assert attempts * delay >= 1200
    timeout = int(workflow("release-verify.yml")["jobs"]["verify-npm"]["timeout-minutes"])
    assert timeout * 60 > attempts * delay


def test_pypi_install_failure_fails(tmp_path):
    executable = tmp_path / "verify-venv/bin/pip"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    executable.chmod(0o755)
    script = step(
        "release-verify.yml", "verify-pypi", "Verify pip can install (smoke)"
    )["run"]
    result = shell(tmp_path, script, {"python3": "exit 0"})
    assert result.returncode != 0, result.stdout + result.stderr


def test_pypi_smoke_selects_cpu_provider(tmp_path):
    """A clean 2.0.2 install needs an explicit ORT provider to import the CLI."""
    bin_dir = tmp_path / "verify-venv/bin"
    bin_dir.mkdir(parents=True)
    pip = bin_dir / "pip"
    pip.write_text(
        '#!/bin/sh\nif [ "$1" = install ]; then\n'
        '  case "$2" in "piper-plus[cpu]=="*) touch provider-installed ;;\n'
        "  *) exit 1 ;; esac\nfi\n",
        encoding="utf-8",
    )
    python = bin_dir / "python"
    python.write_text("#!/bin/sh\ntest -f provider-installed\n", encoding="utf-8")
    pip.chmod(0o755)
    python.chmod(0o755)
    script = step(
        "release-verify.yml", "verify-pypi", "Verify pip can install (smoke)"
    )["run"]
    result = shell(tmp_path, script, {"python3": "exit 0"})
    assert result.returncode == 0, result.stdout + result.stderr


def test_release_wheel_smoke_selects_cpu_provider(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "piper_plus-2.0.2-py3-none-any.whl").touch()
    script = step(
        "dev-build-all.yml", "test_python_wheels", "Install wheel and dependencies"
    )["run"]
    result = shell(
        tmp_path,
        script,
        {
            "pip": 'for arg in "$@"; do\n'
            'case "$arg" in *.whl\\[cpu\\]) touch provider-installed ;;\n'
            "*.whl) exit 1 ;; esac\ndone\n",
            "python": 'if [ "$1" = -c ]; then test -f provider-installed; fi',
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "provider-installed").exists()


def test_bad_npm_attestation_fails(tmp_path):
    script = step(
        "release-verify.yml", "verify-npm", "Verify SLSA attestation via gh CLI"
    )["run"]
    result = shell(
        tmp_path,
        script,
        {
            "npm": "touch package.tgz",
            "gh": "exit 1",
        },
    )
    assert result.returncode != 0, result.stdout + result.stderr


def test_release_creation_never_deletes_an_existing_release_or_tag():
    script = step("dev-create-release.yml", "create_release", "Create Release")["run"]
    assert "gh release delete" not in script
    assert "push origin --delete" not in script


def test_missing_nuget_credential_fails(tmp_path):
    script = step("release-csharp.yml", "publish_nuget", "Publish to NuGet")["run"]
    result = shell(tmp_path, script, env={"NUGET_API_KEY": ""})
    assert result.returncode != 0, result.stdout + result.stderr


def test_nuget_publishes_with_trusted_publishing_key():
    steps = workflow("release-csharp.yml")["jobs"]["publish_nuget"]["steps"]
    names = [s.get("name") for s in steps]
    login = steps[names.index("Log in to NuGet (Trusted Publishing)")]
    publish = steps[names.index("Publish to NuGet")]
    assert login["uses"].startswith("NuGet/login@")
    assert names.index(login["name"]) + 1 == names.index("Publish to NuGet")
    assert publish["env"]["NUGET_API_KEY"] == (
        "${{ steps.%s.outputs.NUGET_API_KEY }}" % login["id"]
    )
    permissions = workflow("release-csharp.yml")["jobs"]["publish_nuget"]["permissions"]
    assert permissions["id-token"] == "write"
    assert "secrets.NUGET_API_KEY" not in (
        ROOT / ".github/workflows/release-csharp.yml"
    ).read_text(encoding="utf-8")


def test_nuget_packs_with_only_the_pinned_sdk():
    """A rerun must rebuild the published bytes (#959).

    SDK feature bands ship separately built reference packs under the same
    version, and the first one installed wins, so the preinstalled SDKs of the
    runner image changed PiperPlus.Core.dll between reruns of 0.6.0.
    """
    job = workflow("release-csharp.yml")["jobs"]["publish_nuget"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", job["env"]["NUGET_PACK_SDK"])
    names = [s.get("name") for s in job["steps"]]
    setup = job["steps"][names.index("Setup .NET")]
    assert setup["with"]["dotnet-version"] == "${{ env.NUGET_PACK_SDK }}"
    assert setup["env"]["DOTNET_INSTALL_DIR"] == "${{ runner.temp }}/dotnet-pack"
    check = names.index("Check that only the pinned .NET SDK is installed")
    assert names.index("Setup .NET") + 1 == check < names.index("Pack NuGet packages")


@pytest.mark.parametrize(
    "listing,ok",
    [
        (["10.0.404 [/runner/temp/dotnet-pack/sdk]"], True),
        (
            [
                "10.0.115 [/runner/temp/dotnet-pack/sdk]",
                "10.0.404 [/runner/temp/dotnet-pack/sdk]",
            ],
            False,
        ),
        (["10.0.404 [/usr/share/dotnet/sdk]"], False),
        (["10.0.405 [/runner/temp/dotnet-pack/sdk]"], False),
    ],
)
def test_nuget_sdk_check_rejects_other_sdks(tmp_path, listing, ok):
    script = step(
        "release-csharp.yml", "publish_nuget", "Check that only the pinned .NET SDK is installed"
    )["run"]
    stub = "cat <<'EOF'\n" + "\n".join(listing) + "\nEOF"
    result = shell(
        tmp_path,
        script,
        {"dotnet": stub},
        {"NUGET_PACK_SDK": "10.0.404", "RUNNER_TEMP": "/runner/temp"},
    )
    assert (result.returncode == 0) is ok, result.stdout + result.stderr


def test_missing_crates_credential_fails(tmp_path):
    script = step(
        "release-rust.yml",
        "publish_crates",
        "Publish piper-plus-g2p (dependency)",
    )["run"]
    result = shell(tmp_path, script, env={"CARGO_REGISTRY_TOKEN": ""})
    assert result.returncode != 0, result.stdout + result.stderr


def test_missing_wheels_fail(tmp_path):
    (tmp_path / "dist").mkdir()
    script = step("dev-create-release.yml", "publish_pypi", "Check wheels")["run"]
    result = shell(tmp_path, script)
    assert result.returncode != 0, result.stdout + result.stderr


def test_verify_uses_publishing_revision_in_all_checkouts():
    jobs = workflow("release-verify.yml")["jobs"]
    gate_checkout = jobs["gate"]["steps"][0]
    assert gate_checkout.get("with", {}).get("ref") == "${{ github.sha }}"
    assert any(step.get("id") == "validate-source" for step in jobs["gate"]["steps"])
    assert "source_sha" in jobs["gate"]["outputs"]
    for name, job in jobs.items():
        if name.startswith("verify-"):
            checkout = job["steps"][0]
            assert "needs.gate.outputs.source_sha" in checkout.get("with", {}).get(
                "ref", ""
            )


def test_workflow_run_source_is_validated_before_any_untrusted_checkout():
    jobs = workflow("release-verify.yml")["jobs"]
    gate = jobs["gate"]
    checkout = gate["steps"][0]
    assert checkout.get("with", {}).get("ref") == "${{ github.sha }}"
    validation = next(
        step for step in gate["steps"] if step.get("id") == "validate-source"
    )
    script = validation["run"]
    assert "github.event.workflow_run.head_sha" in str(validation.get("env", {}))
    assert "refs/tags/" in script
    assert "git fetch --no-tags origin" in script
    assert "git rev-list -n 1" in script
    assert "git merge-base --is-ancestor" in script
    assert "head_repository" in script or "UPSTREAM_REPOSITORY" in validation.get(
        "env", {}
    )


def test_release_verify_skips_pr_dry_runs():
    gate_if = workflow("release-verify.yml")["jobs"]["gate"]["if"]
    assert "github.event.workflow_run.event != 'pull_request'" in gate_if


def _release_tag_fixture(tmp_path, tag: str) -> tuple[Path, str]:
    repo = tmp_path / "release-source"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Release Test"], cwd=repo, check=True
    )
    (repo / "VERSION").write_text("2.0.0\n", encoding="utf-8")
    subprocess.run(["git", "add", "VERSION"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "release fixture"], cwd=repo, check=True)
    subprocess.run(["git", "branch", "-M", "dev"], cwd=repo, check=True)
    subprocess.run(["git", "tag", tag], cwd=repo, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(repo)], cwd=repo, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    return repo, sha


@pytest.mark.parametrize(
    ("workflow_name", "tag"),
    [
        ("Manual Release", "v2.0.2"),
        ("Release Rust patch", "rust-v0.5.4"),
        ("Release CSharp patch", "csharp-v0.6.1"),
        ("Release Kotlin G2P (Maven Central)", "kotlin-g2p-v1.1.0"),
        ("Release Shared Library", "v2.0.0"),
    ],
)
def test_workflow_dispatch_accepts_verified_release_tags(tmp_path, workflow_name, tag):
    repo, sha = _release_tag_fixture(tmp_path, tag)
    validation = next(
        step
        for step in workflow("release-verify.yml")["jobs"]["gate"]["steps"]
        if step.get("id") == "validate-source"
    )
    env = {
        "EVENT_NAME": "workflow_run",
        "REF_PROTECTED": "false",
        "UPSTREAM_EVENT": "workflow_dispatch",
        "UPSTREAM_WORKFLOW": workflow_name,
        "UPSTREAM_REPOSITORY": "ayutaz/piper-plus",
        "UPSTREAM_BRANCH": tag,
        "UPSTREAM_SHA": sha,
        "GITHUB_REPOSITORY": "ayutaz/piper-plus",
        "GITHUB_SHA": sha,
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }
    result = subprocess.run(
        ["bash", "-c", validation["run"]],
        cwd=repo,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"source_sha={sha}" in (tmp_path / "output").read_text(encoding="utf-8")


def test_workflow_dispatch_rejects_untrusted_branch(tmp_path):
    repo, sha = _release_tag_fixture(tmp_path, "v2.0.2")
    validation = next(
        step
        for step in workflow("release-verify.yml")["jobs"]["gate"]["steps"]
        if step.get("id") == "validate-source"
    )
    result = subprocess.run(
        ["bash", "-c", validation["run"]],
        cwd=repo,
        env={
            **os.environ,
            "EVENT_NAME": "workflow_run",
            "UPSTREAM_EVENT": "workflow_dispatch",
            "UPSTREAM_WORKFLOW": "Manual Release",
            "UPSTREAM_REPOSITORY": "ayutaz/piper-plus",
            "UPSTREAM_BRANCH": "feature/release-preview",
            "UPSTREAM_SHA": sha,
            "GITHUB_REPOSITORY": "ayutaz/piper-plus",
            "GITHUB_SHA": sha,
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "tag" in result.stdout + result.stderr


def test_workflow_dispatch_rejects_tag_sha_mismatch(tmp_path):
    repo, sha = _release_tag_fixture(tmp_path, "rust-v0.5.4")
    validation = next(
        step
        for step in workflow("release-verify.yml")["jobs"]["gate"]["steps"]
        if step.get("id") == "validate-source"
    )
    wrong_sha = "0" * 40
    result = subprocess.run(
        ["bash", "-c", validation["run"]],
        cwd=repo,
        env={
            **os.environ,
            "EVENT_NAME": "workflow_run",
            "UPSTREAM_EVENT": "workflow_dispatch",
            "UPSTREAM_WORKFLOW": "Release Rust patch",
            "UPSTREAM_REPOSITORY": "ayutaz/piper-plus",
            "UPSTREAM_BRANCH": "rust-v0.5.4",
            "UPSTREAM_SHA": wrong_sha,
            "GITHUB_REPOSITORY": "ayutaz/piper-plus",
            "GITHUB_SHA": sha,
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_workflow_dispatch_rejects_tag_outside_protected_dev(tmp_path):
    repo, dev_sha = _release_tag_fixture(tmp_path, "v2.0.2")
    subprocess.run(["git", "switch", "-qc", "untrusted"], cwd=repo, check=True)
    (repo / "untrusted.txt").write_text("untrusted\n", encoding="utf-8")
    subprocess.run(["git", "add", "untrusted.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "untrusted release"], cwd=repo, check=True)
    subprocess.run(["git", "tag", "rust-v0.5.5"], cwd=repo, check=True)
    tag_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    validation = next(
        step
        for step in workflow("release-verify.yml")["jobs"]["gate"]["steps"]
        if step.get("id") == "validate-source"
    )
    result = subprocess.run(
        ["bash", "-c", validation["run"]],
        cwd=repo,
        env={
            **os.environ,
            "EVENT_NAME": "workflow_run",
            "UPSTREAM_EVENT": "workflow_dispatch",
            "UPSTREAM_WORKFLOW": "Release Rust patch",
            "UPSTREAM_REPOSITORY": "ayutaz/piper-plus",
            "UPSTREAM_BRANCH": "rust-v0.5.5",
            "UPSTREAM_SHA": tag_sha,
            "GITHUB_REPOSITORY": "ayutaz/piper-plus",
            "GITHUB_SHA": dev_sha,
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_no_release_verify_checkout_uses_raw_workflow_run_sha():
    jobs = workflow("release-verify.yml")["jobs"]
    for job in jobs.values():
        for step in job.get("steps", []):
            if "actions/checkout@" not in step.get("uses", ""):
                continue
            ref = step.get("with", {}).get("ref", "")
            assert "github.event.workflow_run.head_sha" not in ref


def test_release_version_is_validated_without_mutating_checkout_version():
    steps = workflow("dev-create-release.yml")["jobs"]["create_release"]["steps"]
    assert not any(s.get("name") == "Update VERSION file dynamically" for s in steps)
    script = next(s["run"] for s in steps if s.get("name") == "Validate version format")
    assert "grep -qE" in script


@pytest.mark.parametrize("result", ["success", "failure", "skipped", "cancelled"])
def test_release_summary_is_a_real_gate(tmp_path, result):
    script = step("dev-create-release.yml", "release_summary", "Summary")["run"]
    script = re.sub(r"\$\{\{ needs\.[^.]+\.result \}\}", result, script)
    outcome = shell(
        tmp_path, script, env={"GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}
    )
    assert (outcome.returncode == 0) == (result == "success")


def test_crates_are_packaged_attested_and_published_in_dependency_order():
    steps = workflow("release-rust.yml")["jobs"]["publish_crates"]["steps"]
    positions = []
    for crate, title in [
        ("piper-plus-g2p", "Publish piper-plus-g2p (dependency)"),
        ("piper-plus", "Publish piper-plus (core)"),
        ("piper-plus-cli", "Publish piper-plus-cli"),
    ]:
        packed = next(
            i for i, s in enumerate(steps) if s.get("name") == f"Package {crate}"
        )
        attested = next(
            i for i, s in enumerate(steps) if s.get("name") == f"Attest {crate}"
        )
        published = next(i for i, s in enumerate(steps) if s.get("name") == title)
        positions.extend([packed, attested, published])
    assert positions == sorted(positions)


def test_release_contracts_are_always_required_on_prs():
    ci = workflow("ci.yml")
    job = ci["jobs"]["release-contract"]
    assert "if" not in job
    assert "release-contract" in ci["jobs"]["ci-required"]["needs"]
    assert any(
        "test_release_publish_enforcement.py" in s.get("run", "") for s in job["steps"]
    )
    gate = ci["jobs"]["ci-required"]
    # ci-required requires every --always-run job to be `success`; skipped is
    # accepted only for the path-filtered jobs (scripts/check_ci_required.py).
    assert any(
        "check_ci_required.py --always-run" in s.get("run", "")
        and "release-contract"
        in s["run"].split("--always-run ", 1)[1].split()[0].split(",")
        for s in gate["steps"]
    )


def test_shared_library_release_stays_draft_until_verification():
    release = workflow("release-shared-lib.yml")["jobs"]["release"]
    upload = next(
        s for s in release["steps"] if "action-gh-release" in s.get("uses", "")
    )
    assert upload["with"]["draft"] == "true"


@pytest.mark.parametrize(
    "upstream,packages",
    [
        ("npm publish", "npm"),
        ("Manual Release", "pypi,nuget,crates"),
        ("Release Rust patch", "crates"),
        ("Release Shared Library", ""),
        ("Release Kotlin G2P (Maven Central)", "maven"),
    ],
)
def test_post_publish_verifies_only_the_registries_that_workflow_publishes(
    tmp_path, upstream, packages
):
    (tmp_path / "VERSION").write_text("2.0.0\n", encoding="utf-8")
    output = tmp_path / "output"
    script = step("release-verify.yml", "gate", "Resolve version + package list")["run"]
    result = shell(
        tmp_path,
        script,
        {"git": "printf '0123456789abcdef\\n'"},
        env={
            "INPUT_VERSION": "",
            "INPUT_PACKAGES": "",
            "UPSTREAM_WORKFLOW": upstream,
            "EVENT_NAME": "workflow_run",
            "GITHUB_OUTPUT": str(output),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"packages={packages}\n" in output.read_text(encoding="utf-8")


def test_python_g2p_manual_publication_is_guarded_and_serialized():
    config = workflow("g2p-python-ci.yml")
    assert (
        config["on"]["workflow_dispatch"]["inputs"]["release_tag"]["required"] == "true"
    )
    assert "release_tag" in config["concurrency"]["group"]
    assert (
        config["concurrency"]["cancel-in-progress"]
        == "${{ github.event_name == 'pull_request' }}"
    )
    publish = config["jobs"]["publish"]
    assert "workflow_dispatch" in publish["if"]
    assert "validate-release" in publish["needs"]


def g2p_release_repository(tmp_path):
    source = tmp_path / "src/python/g2p"
    source.mkdir(parents=True)
    (source / "pyproject.toml").write_text(
        '[project]\nversion = "0.3.0"\n', encoding="utf-8"
    )
    (source / "dictionary.json").write_text('{"original": true}\n', encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/check_python_release_wheel.py").write_text(
        "# wheel verifier\n", encoding="utf-8"
    )

    def git(*args):
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=Release Test",
                "-c",
                "user.email=release-test@example.invalid",
                *args,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init")
    git("add", ".")
    git("commit", "-m", "release source")
    git("tag", "python-g2p-v0.3.0")
    ci = tmp_path / ".github/workflows"
    ci.mkdir(parents=True)
    (ci / "g2p-python-ci.yml").write_text("# add manual dispatch\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "CI recovery only")
    return git, source


def g2p_release_guard(tmp_path, tag="python-g2p-v0.3.0"):
    script = step(
        "g2p-python-ci.yml", "validate-release", "Validate Python G2P release source"
    )["run"]
    return shell(
        tmp_path,
        script,
        env={
            "EVENT_NAME": "workflow_dispatch",
            "RELEASE_TAG": tag,
            "GITHUB_REF": "refs/heads/dev",
            "GITHUB_OUTPUT": str(tmp_path / "guard-output"),
        },
    )


def test_g2p_manual_release_accepts_ci_only_changes(tmp_path):
    g2p_release_repository(tmp_path)
    result = g2p_release_guard(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("kind", ["committed", "dirty", "untracked"])
def test_g2p_manual_release_rejects_changed_package(tmp_path, kind):
    git, source = g2p_release_repository(tmp_path)
    if kind == "untracked":
        (source / "injected.json").write_text("{}\n", encoding="utf-8")
    else:
        (source / "dictionary.json").write_text('{"changed": true}\n', encoding="utf-8")
        if kind == "committed":
            git("add", ".")
            git("commit", "-m", "changed package source")
    result = g2p_release_guard(tmp_path)
    assert result.returncode != 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "tag", ["python-g2p-v0.4.0", "python-g2p-v0.3.0;touch injected"]
)
def test_g2p_manual_release_rejects_invalid_or_mismatched_tag(tmp_path, tag):
    g2p_release_repository(tmp_path)
    result = g2p_release_guard(tmp_path, tag)
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (tmp_path / "injected").exists()


def test_g2p_manual_release_rejects_missing_tag(tmp_path):
    git, _ = g2p_release_repository(tmp_path)
    git("tag", "-d", "python-g2p-v0.3.0")
    result = g2p_release_guard(tmp_path)
    assert result.returncode != 0, result.stdout + result.stderr


def test_rust_patch_requires_actual_inference_and_immutable_tag():
    data = workflow("release-rust.yml")
    jobs = data["jobs"]
    assert jobs["create_release"]["needs"] == ["validate", "test"]
    assert jobs["publish_crates"]["needs"] == "create_release"
    assert jobs["rust-cli"]["needs"] == "create_release"
    validation = step("release-rust.yml", "validate", "Validate immutable Rust tag")[
        "run"
    ]
    assert "refs/tags/rust-v${RELEASE_VERSION}^{commit}" in validation
    assert "git rev-parse HEAD" in validation
    assert "workspace" in validation
    steps = jobs["test"]["steps"]
    assert any("build_embedding_fixture.py" in s.get("run", "") for s in steps)
    assert any("--test test_embedding_dimensions" in s.get("run", "") for s in steps)
    archive_steps = jobs["rust-cli"]["steps"]
    assert any(
        s.get("uses", "").startswith("actions/attest-build-provenance@")
        for s in archive_steps
    )
    assert "--clobber" not in str(archive_steps)


def test_rust_pr_ci_requires_real_embedding_fixture_inference():
    steps = workflow("rust-tests.yml")["jobs"]["test"]["steps"]
    assert any("build_embedding_fixture.py" in s.get("run", "") for s in steps)
    assert any("--test test_embedding_dimensions" in s.get("run", "") for s in steps)


def test_rust_coverage_prepares_mandatory_embedding_fixtures():
    steps = workflow("rust-tests.yml")["jobs"]["coverage"]["steps"]
    coverage_index = next(
        i
        for i, s in enumerate(steps)
        if "cargo llvm-cov --workspace" in s.get("run", "")
    )
    fixture_index = next(
        (
            i
            for i, s in enumerate(steps)
            if "build_embedding_fixture.py" in s.get("run", "")
        ),
        None,
    )
    assert fixture_index is not None, "Coverage must build required ONNX fixtures"
    assert fixture_index < coverage_index
    assert "onnx==1.22.0" in steps[fixture_index]["run"]


@pytest.mark.parametrize("job", ["verify-maven", "verify-nuget"])
def test_registry_verifiers_wait_for_bounded_distribution_propagation(job):
    config = workflow("release-verify.yml")["jobs"][job]
    script = "\n".join(s.get("run", "") for s in config["steps"])
    assert "--retry 120" in script
    assert "--retry-all-errors" in script
    assert "--retry-max-time 1200" in script
    assert "--max-time 30" in script
    assert int(config["timeout-minutes"]) >= (90 if job == "verify-maven" else 45)


def test_release_drafter_protects_tagged_and_asset_drafts():
    spec = importlib.util.spec_from_file_location(
        "draft_guard", ROOT / "scripts/check_release_drafter_guard.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    releases = [
        {"id": 1, "draft": True, "tag_name": "v1.13.1", "assets": []},
        {"id": 2, "draft": True, "tag_name": "v2.0.0", "assets": []},
        {
            "id": 3,
            "draft": True,
            "tag_name": "rust-v0.5.1",
            "assets": [{"name": "cli.zip"}],
        },
        {
            "id": 4,
            "draft": False,
            "tag_name": "v1.13.0",
            "assets": [{"name": "cli.zip"}],
        },
    ]
    assert module.protected_drafts(releases, {"v2.0.0", "v1.13.0"}) == [2, 3]
    assert module.protected_drafts([releases[0], releases[3]], {"v1.13.0"}) == []
    config = workflow("release-drafter.yml")
    steps = config["jobs"]["update_release_draft"]["steps"]
    guard = next(
        s for s in steps if "check_release_drafter_guard.py" in s.get("run", "")
    )
    action = next(
        s
        for s in steps
        if s.get("uses", "").startswith("release-drafter/release-drafter@")
    )
    assert guard["id"] == "guard"
    assert action["if"] == "steps.guard.outputs.safe_to_update == 'true'"


def test_csharp_patch_selects_only_nuget_registry(tmp_path):
    result = shell(
        tmp_path,
        step("release-verify.yml", "gate", "Resolve version + package list")["run"],
        stubs={"git": "echo verified-source"},
        env={
            "INPUT_VERSION": "0.5.1",
            "INPUT_PACKAGES": "",
            "UPSTREAM_WORKFLOW": "Release CSharp patch",
            "EVENT_NAME": "workflow_run",
            "GITHUB_OUTPUT": str(tmp_path / "output"),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "packages=nuget" in (tmp_path / "output").read_text(encoding="utf-8")


def test_csharp_patch_requires_cache_regression_before_publication():
    jobs = workflow("release-csharp.yml")["jobs"]
    assert jobs["create_release"]["needs"] == ["validate", "test"]
    assert jobs["publish_nuget"]["needs"] == "create_release"
    assert jobs["csharp-cli"]["needs"] == "create_release"
    assert any("CacheStorageTests" in s.get("run", "") for s in jobs["test"]["steps"])
    assert any(
        s.get("uses", "").startswith("actions/attest-build-provenance@")
        for s in jobs["csharp-cli"]["steps"]
    )


@pytest.mark.parametrize(
    "reference,project_version,matching_source,success",
    [
        ("refs/tags/csharp-v0.5.1", "0.5.1", True, True),
        ("refs/heads/dev", "0.5.1", True, False),
        ("refs/tags/csharp-v0.5.1", "0.5.0", True, False),
        ("refs/tags/csharp-v0.5.1", "0.5.1", False, False),
    ],
)
def test_csharp_patch_validates_immutable_tag_and_both_versions(
    tmp_path, reference, project_version, matching_source, success
):
    for project in ("PiperPlus.Core", "PiperPlus.Cli"):
        folder = tmp_path / "src/csharp" / project
        folder.mkdir(parents=True)
        (folder / f"{project}.csproj").write_text(
            f"<Project><PropertyGroup><Version>{project_version}</Version></PropertyGroup></Project>\n",
            encoding="utf-8",
        )
    python_path = Path(sys.executable).as_posix()
    if os.name == "nt":
        python_path = "/" + python_path[0].lower() + python_path[2:]
    git = "echo verified-source" if matching_source else 'echo "$2"'
    result = shell(
        tmp_path,
        step("release-csharp.yml", "validate", "Validate immutable CSharp tag")["run"],
        stubs={"git": git, "python3": f'exec "{python_path}" "$@"'},
        env={"RELEASE_VERSION": "0.5.1", "GITHUB_REF": reference},
    )
    assert (result.returncode == 0) is success, result.stdout + result.stderr
