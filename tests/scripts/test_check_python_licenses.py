"""Negative cases for dependency closure and installed metadata auditing."""

import tomllib
from email.message import Message
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from scripts.check_python_licenses import (
    FORBIDDEN_DISTRIBUTIONS,
    REVIEWED_LICENSE_TEXT,
    audit,
)


class Distribution:
    def __init__(self, name, requires=(), license="MIT", classifier=None):
        self.metadata = Message()
        self.metadata["Name"] = name
        self.metadata["Version"] = "1.0"
        self.metadata["License-Expression"] = license
        if classifier:
            self.metadata["Classifier"] = classifier
        self.version = "1.0"
        self.requires = list(requires)


def test_old_english_distributions_are_absent_from_every_python_lock():
    root = Path(__file__).resolve().parents[2]
    for relative in ("uv.lock", "environments/webui/uv.lock", "src/python/g2p/uv.lock"):
        lock = tomllib.loads((root / relative).read_text(encoding="utf-8"))
        names = {canonicalize_name(p["name"]) for p in lock["package"]}
        assert not names & FORBIDDEN_DISTRIBUTIONS, relative


def test_no_supported_extra_or_space_restores_old_english_dependency():
    root = Path(__file__).resolve().parents[2]
    declarations = []
    for relative in (
        "pyproject.toml",
        "src/python/pyproject.toml",
        "src/python_run/pyproject.toml",
        "src/python/g2p/pyproject.toml",
        "environments/webui/pyproject.toml",
    ):
        project = tomllib.loads((root / relative).read_text(encoding="utf-8"))[
            "project"
        ]
        declarations.extend(project.get("dependencies", []))
        for dependencies in project.get("optional-dependencies", {}).values():
            declarations.extend(dependencies)
    for relative in (
        "src/python_run/requirements.txt",
        "huggingface-space/requirements.txt",
    ):
        # Lines starting with "-" are pip options (e.g. --extra-index-url).
        declarations.extend(
            line.split("#", 1)[0].strip()
            for line in (root / relative).read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip() and not line.lstrip().startswith("-")
        )
    for declaration in declarations:
        assert (
            canonicalize_name(Requirement(declaration).name)
            not in FORBIDDEN_DISTRIBUTIONS
        )


def test_nested_gpl_dependency_is_rejected_even_with_an_unfamiliar_name():
    distributions = [
        Distribution("app", ["helper"]),
        Distribution("helper", ["copyleft-library"]),
        Distribution("copyleft-library", license="GPL-3.0-or-later"),
    ]
    result = audit(distributions, ["app"])
    assert any("copyleft-library" in e and "GPL" in e for e in result["errors"])


def test_gpl_classifier_is_not_hidden_by_unknown_license():
    dist = Distribution(
        "app",
        license="UNKNOWN",
        classifier="License :: OSI Approved :: GNU General Public License (GPL)",
    )
    assert audit([dist], ["app"])["errors"]


def test_missing_dependency_fails_closed():
    assert audit([Distribution("app", ["missing"])], ["app"])["errors"]


def test_optional_extra_is_included_only_when_selected():
    distributions = [
        Distribution("app", ['bad; extra == "en"']),
        Distribution("bad", license="LGPL-2.1-or-later"),
    ]
    assert not audit(distributions, ["app"])["errors"]
    assert audit(distributions, ["app[en]"])["errors"]


def test_transitive_extra_is_not_lost():
    distributions = [
        Distribution("app", ["helper[en]"]),
        Distribution("helper", ['bad; extra == "en"']),
        Distribution("bad", license="AGPL-3.0-only"),
    ]
    assert audit(distributions, ["app"])["errors"]


def test_version_mismatch_is_an_error():
    assert audit([Distribution("app", ["helper>=2"]), Distribution("helper")], ["app"])[
        "errors"
    ]


def test_version_mismatch_explained_by_an_override_is_accepted():
    """environments/webui overrides gradio's `pillow<13.0` (Pillow 13.0.0 fixes
    5 CRITICAL advisories); the audit accepts exactly that mismatch."""
    distributions = [Distribution("app", ["helper<1"]), Distribution("helper")]
    assert audit(distributions, ["app"], overrides=["helper>=1.0"])["errors"] == []


def test_override_that_the_installed_version_misses_is_still_an_error():
    distributions = [Distribution("app", ["helper<1"]), Distribution("helper")]
    assert audit(distributions, ["app"], overrides=["helper>=2"])["errors"]


def test_override_of_another_package_does_not_hide_a_mismatch():
    distributions = [Distribution("app", ["helper>=2"]), Distribution("helper")]
    assert audit(distributions, ["app"], overrides=["other>=1"])["errors"]


def test_overrides_are_read_from_the_webui_pyproject():
    from scripts.check_python_licenses import load_overrides

    root = Path(__file__).resolve().parents[2]
    assert load_overrides(root / "environments" / "webui" / "pyproject.toml") == [
        "pillow>=13.0.0"
    ]


def test_unused_distance_installation_is_detected():
    result = audit([Distribution("app"), Distribution("Distance")], ["app"])
    assert any("distance" in e.lower() for e in result["errors"])


def test_permissive_licenses_are_retained_in_report():
    distributions = [
        Distribution("app", ["helper"]),
        Distribution("helper", license="Apache-2.0 AND CNRI-Python"),
    ]
    result = audit(distributions, ["app"])
    assert not result["errors"]
    assert set(result["packages"]) == {"app", "helper"}


def test_short_non_spdx_gpl_spelling_is_detected():
    assert audit([Distribution("app", license="GPLv3")], ["app"])["errors"]


def test_absent_license_fails_closed():
    assert audit([Distribution("app", license="")], ["app"])["errors"]


MIT_TEXT = """MIT License

Copyright (c) 2024 Example

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions.
"""


def _long_license(text, name="app"):
    dist = Distribution(name, license="")
    dist.metadata["License"] = text
    assert len(text) >= 300
    return dist


def test_gpl_text_after_the_first_line_of_a_long_license_is_detected():
    # Only the first line of a License field of 300+ characters used to be
    # checked (#1060).
    text = (
        "Copyright (C) 2024 Example Authors\n\n"
        "This program is free software: you can redistribute it and/or modify\n"
        "it under the terms of the GNU General Public License as published by\n"
        "the Free Software Foundation, either version 3 of the License, or\n"
        "(at your option) any later version. This program is distributed in\n"
        "the hope that it will be useful, but WITHOUT ANY WARRANTY.\n"
    )
    result = audit([_long_license(text)], ["app"])
    assert any("GPL" in e for e in result["errors"])


def test_lgpl_in_a_bundled_section_of_a_long_license_is_detected():
    text = MIT_TEXT + "\n\nBundled libfoo is licensed under LGPL-2.1-or-later.\n"
    assert audit([_long_license(text)], ["app"])["errors"]


def test_long_permissive_license_passes():
    assert audit([_long_license(MIT_TEXT)], ["app"])["errors"] == []


# pandas ships the PSF license text, whose history table says
# "GPL-compatible" and whose CNRI clause names the GNU General Public License.
PSF_HISTORY = MIT_TEXT + (
    "\nHistorically, most, but not all, Python releases have also been\n"
    "GPL-compatible. (1) GPL-compatible doesn't mean that we're distributing\n"
    "Python under the GPL. ... non-separable material that was previously\n"
    "distributed under the GNU General Public License (GPL) ...\n"
)


def test_reviewed_distribution_long_text_is_checked_on_its_first_line_only():
    assert "pandas" in REVIEWED_LICENSE_TEXT
    assert audit([_long_license(PSF_HISTORY, "pandas")], ["pandas"])["errors"] == []


def test_reviewed_distribution_with_a_gpl_first_line_is_still_rejected():
    text = "GNU General Public License v3\n" + PSF_HISTORY
    assert audit([_long_license(text, "pandas")], ["pandas"])["errors"]


# The Linux numpy wheel lists the vendored libgfortran under the GCC runtime
# library exception after numpy's own BSD text.
NUMPY_LINUX = MIT_TEXT + (
    "\nName: GCC runtime library\nFiles: numpy.libs/libgfortran*.so\n"
    "License: GPL-3.0-with-GCC-exception\n"
    "  under the terms of the GNU General Public License as published by\n"
)


def test_numpy_vendored_gcc_runtime_text_is_reviewed():
    assert "numpy" in REVIEWED_LICENSE_TEXT
    assert audit([_long_license(NUMPY_LINUX, "numpy")], ["numpy"])["errors"] == []
    assert audit([_long_license(NUMPY_LINUX)], ["app"])["errors"]


def test_unreviewed_distribution_with_the_same_text_is_rejected():
    assert audit([_long_license(PSF_HISTORY)], ["app"])["errors"]


def test_every_reviewed_entry_has_a_reason():
    assert REVIEWED_LICENSE_TEXT
    assert all(reason.strip() for reason in REVIEWED_LICENSE_TEXT.values())
