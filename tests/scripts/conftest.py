"""Shared setup for tests/scripts.

``yaml.safe_load`` reads through libyaml (``CSafeLoader``) here. The scripts
under test parse the workflows with ``yaml.safe_load``, many tests do so per
case, and the pure-Python parser made that the bulk of the suite's time (about
18 of the 18.6 minutes of CircleCI's ``scripts-tests-ubuntu`` on 2 vCPU).
CSafeLoader keeps SafeLoader's constructor and resolver, so the documents are
the same; ``test_yaml_loader.py`` checks that on every tracked YAML file. The
scripts themselves keep the pure-Python loader when run on their own. Tests
that run without PyYAML installed (some lint-gates steps) are left alone.
"""

from __future__ import annotations


try:
    import yaml
except ImportError:  # some lint-gates steps run a test without PyYAML
    yaml = None

if yaml is not None and hasattr(yaml, "CSafeLoader"):

    def _safe_load(stream):
        return yaml.load(stream, Loader=yaml.CSafeLoader)  # noqa: S506 - a safe loader

    yaml.safe_load = _safe_load
