"""Contract checks for the bounded, non-publishing Gradle resolver action."""

from pathlib import Path


ACTION = Path(__file__).parents[2] / ".github" / "actions" / "gradle-resolve" / "action.yml"


def test_gradle_resolver_is_bounded_and_delays_retries():
    text = ACTION.read_text(encoding="utf-8")
    assert "for attempt in 1 2 3" in text
    assert "sleep 15" in text
    assert "attempt ${attempt}/3" in text
    assert "exit 1" in text


def test_gradle_resolver_has_no_publishing_task_input():
    text = ACTION.read_text(encoding="utf-8")
    assert "task:" not in text
    assert "publish" not in text.lower()


def test_gradle_resolver_uses_only_gradlew_task():
    text = ACTION.read_text(encoding="utf-8")
    assert "./gradlew :help --configure-on-demand -Pandroid.builder.sdkDownload=false --no-daemon --stacktrace" in text
    assert "--refresh-dependencies" not in text
