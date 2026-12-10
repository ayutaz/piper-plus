"""The HF Space deploy and its PR check must install the same dependencies.

Regression (#1098): #985 made ``piper_plus.phonemize.ssml`` import
``defusedxml``. ``deploy-huggingface.yml`` ran its pre-deploy import check
after a hand-listed ``pip install numpy onnxruntime huggingface_hub`` and
failed on every dev push from 2026-12-03, while ``test-hf-space.yml`` passed
on the PR: it installed ``huggingface-space/requirements.txt`` (where
``nltk`` happens to pull ``defusedxml`` in) plus the local g2p package, and
never ran the pre-deploy import list. The two workflows installed different
dependency sets and checked different module lists, so the PR could not see
what the deploy would hit.

These tests pin:

* ``huggingface-space/requirements.txt`` names every dependency of the
  runtime packages the Space vendors as source (``check_hf_space_requirements``).
* Both workflows run the shared ``scripts/validate_hf_space_imports.py``
  and, before it, run exactly the same ``pip install`` commands.
* The PR bundle carries every source tree the deploy bundle carries.
* The pre-deploy module list is not shortened.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
CHECK_SCRIPT = SCRIPTS / "check_hf_space_requirements.py"
VALIDATE_SCRIPT = SCRIPTS / "validate_hf_space_imports.py"
BUNDLE_SCRIPT = SCRIPTS / "prepare_hf_space_bundle.py"
DEPLOY_WF = REPO_ROOT / ".github" / "workflows" / "deploy-huggingface.yml"
TEST_WF = REPO_ROOT / ".github" / "workflows" / "test-hf-space.yml"
VALIDATE_CMD = "python scripts/validate_hf_space_imports.py hf-space-deploy"

# The module list the pre-deploy step checked before #1098. The shared
# script may add modules but must keep every one of these.
ORIGINAL_PRE_DEPLOY_MODULES = {
    ("piper_train.infer_onnx", "text_to_phoneme_ids_and_prosody"),
    ("piper_plus_g2p", "get_phonemizer"),
    ("piper_plus_g2p.base", "Phonemizer"),
    ("piper_plus_g2p.multilingual", "UnicodeLanguageDetector"),
    ("piper_plus_g2p.registry", "get_phonemizer"),
    ("piper_plus_g2p.encode.encoder", "PiperEncoder"),
    ("piper_train.vits.utils", "audio_float_to_int16"),
    ("piper_train.vits.wavfile", "write"),
    ("piper_plus.voice", "PiperVoice"),
    ("piper_plus.phonemize.multilingual", "MultilingualPhonemizer"),
    ("zero_shot", "ZeroShotEngine"),
}


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader, f"cannot load {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _steps(workflow: Path) -> list[dict]:
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    (job,) = data["jobs"].values()
    return job["steps"]


def _paths(workflow: Path, event: str) -> list[str]:
    data = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    trigger = data.get(True, data.get("on", {}))
    return list(trigger[event]["paths"])


def _pip_installs_before_validation(workflow: Path) -> list[str]:
    """Every ``pip install`` line run before the shared import validation."""
    installs: list[str] = []
    for step in _steps(workflow):
        run = step.get("run", "")
        lines = [line.strip() for line in run.splitlines()]
        for line in lines:
            if line == VALIDATE_CMD:
                return installs
            if line.startswith("pip install"):
                installs.append(line)
    raise AssertionError(f"{workflow.name} never runs `{VALIDATE_CMD}`")


def _step(workflow: Path, name_part: str) -> dict:
    matches = [s for s in _steps(workflow) if name_part in s.get("name", "")]
    assert len(matches) == 1, f"{workflow.name}: expected one step named *{name_part}*"
    return matches[0]


# --------------------------------------------------------- requirements check


def test_space_requirements_cover_vendored_runtime_deps():
    """The real repository passes the requirements check (RED before #1098)."""
    result = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_space_requirements_meet_vendored_version_floors():
    mod = _load(CHECK_SCRIPT)
    assert mod.version_floor_mismatches(REPO_ROOT) == []


def test_floor_comparison_keeps_strict_source_bounds(tmp_path: Path):
    mod = _load(CHECK_SCRIPT)
    _write(tmp_path / "src/python_run/requirements.txt", "demo>1.2\n")
    _write(tmp_path / "src/python_run/pyproject.toml", "[project]\n")
    _write(tmp_path / "src/python/g2p/pyproject.toml", "[project]\n")
    _write(tmp_path / "huggingface-space/requirements.txt", "demo>=1.2\n")
    assert [name for name, _reason in mod.version_floor_mismatches(tmp_path)] == ["demo"]
    _write(tmp_path / "huggingface-space/requirements.txt", "demo>1.2\n")
    assert mod.version_floor_mismatches(tmp_path) == []


def test_conditional_space_floor_does_not_satisfy_unconditional_source(tmp_path: Path):
    mod = _load(CHECK_SCRIPT)
    _write(tmp_path / "src/python_run/requirements.txt", "demo>=1.2\n")
    _write(tmp_path / "src/python_run/pyproject.toml", "[project]\n")
    _write(tmp_path / "src/python/g2p/pyproject.toml", "[project]\n")
    _write(
        tmp_path / "huggingface-space/requirements.txt",
        'demo>=1.2; python_version < "3.0"\n',
    )
    assert [name for name, _reason in mod.version_floor_mismatches(tmp_path)] == ["demo"]


def test_malformed_requirement_is_rejected(tmp_path: Path):
    mod = _load(CHECK_SCRIPT)
    path = tmp_path / "requirements.txt"
    _write(path, "not a requirement !!!\n")
    with pytest.raises(ValueError, match="invalid requirement"):
        mod.requirements_file_names(path)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    _write(
        tmp_path / "src/python_run/requirements.txt",
        "# comment\nnumpy>=1.26.4,<3.0\ndefusedxml>=0.7.1\npyopenjtalk_plus>=0.4\n",
    )
    _write(
        tmp_path / "src/python_run/pyproject.toml",
        '[project.optional-dependencies]\ncpu = ["onnxruntime>=1.26.0"]\n'
        'gpu = ["onnxruntime-gpu>=1.20"]\n',
    )
    _write(
        tmp_path / "src/python/g2p/pyproject.toml",
        "[project.optional-dependencies]\n"
        'ja = ["pyopenjtalk-plus>=0.3,<1"]\n'
        'en = ["nltk>=3.10.4"]\n'
        'zh = ["pypinyin>=0.55.0,<1"]\n'
        'ko = ["g2pk2>=0.0.3,<1"]\n'
        "es = []\nfr = []\npt = []\n",
    )
    return tmp_path


def test_check_reports_missing_dependency(fake_repo: Path):
    mod = _load(CHECK_SCRIPT)
    _write(
        fake_repo / "huggingface-space/requirements.txt",
        "--extra-index-url https://example.invalid/whl\n"
        "numpy>=2.4\nPyOpenJTalk.Plus>=0.4  # comment\nonnxruntime>=1.28\n"
        "nltk>=3.10.4\npypinyin>=0.50\n",
    )
    missing = mod.missing_requirements(fake_repo)
    assert [name for name, _ in missing] == ["defusedxml"]
    assert "src/python_run/requirements.txt" in missing[0][1].replace("\\", "/")


def test_check_passes_when_all_declared(fake_repo: Path):
    mod = _load(CHECK_SCRIPT)
    _write(
        fake_repo / "huggingface-space/requirements.txt",
        "numpy>=2.4\ndefusedxml>=0.7.1\npyopenjtalk-plus>=0.4\n"
        "onnxruntime>=1.28\nnltk>=3.10.4\npypinyin>=0.55.0\n",
    )
    assert mod.missing_requirements(fake_repo) == []


def test_check_ignores_unserved_languages_and_gpu(fake_repo: Path):
    """g2pk2 (ko, not served) and onnxruntime-gpu are not required."""
    mod = _load(CHECK_SCRIPT)
    _write(
        fake_repo / "huggingface-space/requirements.txt",
        "numpy\ndefusedxml\npyopenjtalk-plus\nonnxruntime\nnltk\npypinyin\n"
        "# g2pk2>=0.0.3\n",
    )
    assert mod.missing_requirements(fake_repo) == []


# ------------------------------------------------------ workflow parity


def test_both_workflows_install_the_same_deps_before_validation():
    deploy = _pip_installs_before_validation(DEPLOY_WF)
    pr = _pip_installs_before_validation(TEST_WF)
    assert sorted(set(deploy)) == sorted(set(pr)), (deploy, pr)


def test_both_triggers_cover_shared_bundle_inputs():
    required = {
        "scripts/prepare_hf_space_bundle.py",
        "scripts/generate_model_card.py",
        "data-sources.yml",
        "test/models/multilingual-test-medium.onnx",
        "test/models/multilingual-test-medium.onnx.json",
    }
    for workflow_path in (DEPLOY_WF, TEST_WF):
        for event in ("push", "pull_request"):
            if event not in yaml.safe_load(workflow_path.read_text(encoding="utf-8")).get(
                True, {}
            ):
                continue
            paths = set(_paths(workflow_path, event))
            assert required <= paths, (workflow_path.name, event, required - paths)


def test_deploy_push_paths_cover_vits_bundle_sources():
    """Every vendored vits source copied by deploy wakes the push workflow."""
    paths = set(_paths(DEPLOY_WF, "push"))
    required = {
        "src/python/piper_train/vits/utils.py",
        "src/python/piper_train/vits/wavfile.py",
    }
    assert required <= paths, required - paths


def test_validation_installs_space_requirements_not_a_hand_list():
    installs = _pip_installs_before_validation(DEPLOY_WF)
    assert "pip install -r hf-space-deploy/requirements.txt" in installs
    allowed = {
        "pip install -r hf-space-deploy/requirements.txt",
        "pip install --quiet pyyaml packaging",
        "pip install --quiet pyyaml",
    }
    assert set(installs) <= allowed, installs


def test_deploy_validates_before_uploading():
    names = [s.get("name", "") for s in _steps(DEPLOY_WF)]
    validate = next(i for i, s in enumerate(_steps(DEPLOY_WF)) if VALIDATE_CMD in s.get("run", ""))
    upload = next(i for i, n in enumerate(names) if "deploy to Hugging Face" in n)
    assert validate < upload


def test_deploy_does_not_upgrade_dependencies_after_preflight():
    text = DEPLOY_WF.read_text(encoding="utf-8")
    assert "pip install -U huggingface_hub" not in text


def test_both_workflows_use_the_shared_bundle_builder():
    """Model weights aside, the PR bundle copies what the deploy bundle copies."""
    deploy = _step(DEPLOY_WF, "Prepare HF Space bundle")["run"]
    pr = _step(TEST_WF, "Prepare HF Space bundle")["run"]
    assert "python scripts/prepare_hf_space_bundle.py" in deploy
    assert "python scripts/prepare_hf_space_bundle.py" in pr
    assert "--model multilingual-test-medium" in deploy
    assert "--model multilingual-test-medium" in pr


def test_bundle_builder_names_model_config_and_metadata_inputs():
    text = BUNDLE_SCRIPT.read_text(encoding="utf-8")
    for marker in (
        "f\"{model}.onnx\"",
        "f\"{model}.onnx.json\"",
        "MODEL_CARD.md",
        "LICENSE_ATTRIBUTIONS.md",
        "generate_model_card.py",
    ):
        assert marker in text, marker


def test_bundle_builder_rejects_nonempty_output(tmp_path: Path):
    mod = _load(BUNDLE_SCRIPT)
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "stale.txt").write_text("stale\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mod.prepare_bundle(output)


def test_pre_deploy_module_list_is_not_shortened():
    mod = _load(VALIDATE_SCRIPT)
    assert ORIGINAL_PRE_DEPLOY_MODULES <= set(mod.MODULES)


# ------------------------------------------------------ validator behaviour


def test_validator_fails_on_missing_dependency(tmp_path: Path):
    _write(tmp_path / "piper_plus/__init__.py", "")
    _write(tmp_path / "piper_plus/voice.py", "import no_such_dep_1098\nPiperVoice = 1\n")
    # Run in a fresh interpreter: the full scripts suite can already have a
    # repository piper_plus.voice in sys.modules, which would make
    # validate() import the wrong module instead of this intentionally broken
    # bundle. This mirrors the standalone deploy command on every OS.
    code = """
import importlib.util
import sys
from pathlib import Path

script = Path(sys.argv[1])
bundle = Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("validator_1098", script)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
failed = mod.validate(bundle, [("piper_plus.voice", "PiperVoice")])
expected = ["piper_plus.voice -- No module named 'no_such_dep_1098'"]
if failed != expected:
    raise SystemExit(f"unexpected validator result: {failed!r}")
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", code, str(VALIDATE_SCRIPT), str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_validator_reports_missing_attribute(tmp_path: Path):
    _write(tmp_path / "zero_shot_fake_1098.py", "X = 1\n")
    mod = _load(VALIDATE_SCRIPT)
    failed = mod.validate(tmp_path, [("zero_shot_fake_1098", "ZeroShotEngine")])
    assert failed == ["zero_shot_fake_1098.ZeroShotEngine not found"]


def test_validator_cli_exits_nonzero_and_leaves_no_pycache(tmp_path: Path):
    _write(tmp_path / "piper_plus/__init__.py", "import no_such_dep_1098\n")
    result = subprocess.run(
        [sys.executable, str(VALIDATE_SCRIPT), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "No module named 'no_such_dep_1098'" in result.stdout
    assert "Aborting deployment" in result.stdout
    assert not list(tmp_path.rglob("__pycache__"))
