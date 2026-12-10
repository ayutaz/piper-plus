"""Every dependency-review step allows the same licenses.

security-audit.yml and lint-gates.yml both run actions/dependency-review-action
on pull requests. When their ``allow-licenses`` lists drift, one of the two
checks fails a dependency the other accepts (#989: numpy 2.5.5 declares
``0BSD`` and passed lint-gates but failed Security Audit).
"""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
_ACTION = "actions/dependency-review-action@"


def _allow_licenses() -> dict[str, frozenset[str]]:
    found = {}
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        config = yaml.safe_load(path.read_text("utf-8"))
        for job_id, job in (config.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if not str(step.get("uses", "")).startswith(_ACTION):
                    continue
                raw = (step.get("with") or {}).get("allow-licenses", "")
                found[f"{path.name}:{job_id}"] = frozenset(
                    " ".join(item.split()) for item in raw.split(",") if item.strip()
                )
    return found


def test_dependency_review_steps_exist():
    assert len(_allow_licenses()) >= 2


def test_dependency_review_allow_licenses_match():
    found = _allow_licenses()
    assert len(set(found.values())) == 1, found


def test_dependency_review_allows_no_copyleft_license():
    for where, licenses in _allow_licenses().items():
        copyleft = {lic for lic in licenses if "GPL" in lic.upper()}
        assert not copyleft, (where, copyleft)
