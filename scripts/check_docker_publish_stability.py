"""Check publication invariants without building or accessing registries."""

import re
from pathlib import Path

import yaml


# Only dev writes the cache; a pull request, a docker-v* tag or a dispatch
# on another branch reads it and writes none (Issue #1099). A pull
# request's cache was evicted before its next push read it, and an entry
# saved under a tag ref is never read again. A job may also export nothing.
DEV_ONLY_RE = re.compile(
    r"\$\{\{\s*github\.ref == 'refs/heads/dev' && "
    r"(?:(?P<guard>[\w.]+) && )?"
    r"(?:'(?P<plain>[^']*)'|format\('(?P<fmt>[^']*)',\s*(?P<arg>[\w.]+)\))"
    r" \|\| '' \}\}"
)


def cache_export(value):
    """The cache-to spec dev uses, or None if another ref exports too."""
    m = DEV_ONLY_RE.fullmatch(value.strip())
    if not m:
        return None
    if m.group("plain") is not None:
        return m.group("plain")
    return m.group("fmt").replace("{0}", "${{ " + m.group("arg") + " }}")


FORMAT_RE = re.compile(r"format\('(?P<fmt>[^']*)',\s*(?P<arg>[\w.]+)\)")


def cache_import(value):
    """cache-from with a `format('...scope={0}...', arg)` spelled out."""
    return FORMAT_RE.sub(
        lambda m: m.group("fmt").replace("{0}", "${{ " + m.group("arg") + " }}"),
        str(value),
    )


def pr_load(step):
    """A pull-request-only build that loads an image for tests and publishes nothing.

    A multi-platform build cannot be loaded into docker, so a job that
    publishes one may load a single platform from the same builder on a
    pull request. It pushes nothing, so it cannot change a published digest.
    """
    options = step.get("with", {})
    return (
        step.get("if", "").strip() == "github.event_name == 'pull_request'"
        and options.get("push") is False
        and options.get("load") is True
    )


def check(data):
    errors = []
    scopes = set()
    # Jobs that share one `steps:` list through a YAML alias (the distroless
    # trial jobs) have one build step; its cache scope comes from each job's
    # matrix, so the shared step is checked once, not reported as shared.
    seen_steps = set()
    for name, job in data["jobs"].items():
        if id(job["steps"]) in seen_steps:
            continue
        seen_steps.add(id(job["steps"]))
        steps = [
            s
            for s in job["steps"]
            if s.get("uses", "").startswith("docker/build-push-action@")
        ]
        builds = [s for s in steps if not pr_load(s)]
        for step in steps:
            if pr_load(step) and "cache-to" in step.get("with", {}):
                errors.append(f"{name}: a pull request must not export the cache")
        if not builds:
            continue
        if len(builds) != 1:
            errors.append(f"{name}: build once, mirror the same digest")
        if not 0 < job.get("timeout-minutes", 0) <= 240:
            errors.append(f"{name}: missing bounded job timeout")
        for step in builds:
            options = step.get("with", {})
            if not str(options.get("cache-to", "")).strip():
                continue  # exports no cache
            spec = cache_export(options["cache-to"])
            if spec is None:
                errors.append(f"{name}: only dev may export the cache")
                spec = options["cache-to"]
            cache = dict(p.split("=", 1) for p in spec.split(",") if "=" in p)
            scope = cache.get("scope")
            if not scope or scope in scopes:
                errors.append(f"{name}: cache scope missing or shared")
            scopes.add(scope)
            if cache.get("timeout") != "2m" or cache.get("ignore-error") != "true":
                errors.append(f"{name}: cache export must be bounded and optional")
            if scope and f"scope={scope}" not in cache_import(options.get("cache-from", "")):
                errors.append(f"{name}: import/export cache scope differs")
        hub = [s for s in job["steps"] if s.get("name") == "Push to Docker Hub"]
        if hub and "publish_docker_mirror.py" not in hub[0].get("run", ""):
            errors.append(f"{name}: Docker Hub must preserve the GHCR digest")
    return errors


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    problems = check(
        yaml.safe_load(
            (root / ".github/workflows/docker-build.yml").read_text(encoding="utf-8")
        )
    )
    for problem in problems:
        print(problem)
    raise SystemExit(bool(problems))
