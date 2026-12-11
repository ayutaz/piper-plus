# CircleCI Phase 7 operations audit (2026-12-10)

This record captures the historical PR #1164 pilot and its current enrollment
state. The observations below were captured at
`2026-12-10T19:43:31Z` (2026-12-11 JST).

## Current enrollment and routes

- `gh variable list --repo ayutaz/piper-plus --json name,updatedAt` returned an
  empty list. In particular, `CIRCLECI_TRUSTED_MERGE_SHAS` is not enrolled.
- The exact PR #1164 head `2414c045699b30998faf7e081f53200b1efdc3a6` had only
  the `required-gate/all-workflows` status in the read-only commit-status
  query; there was no current CircleCI status context.
- `.circleci/config.yml` keeps both pilot parameters default-off. GitHub Actions
  remains the production required-check source. The historical receipt is bound
  to its original base, head, and merge tuple.

## Immutable historical tuple

The GitHub `Scripts Tests` run was `48541885437` for PR #1164. Its original
attempt checked out the exact merge ref
`56a990b6eee41329a77d788a95999a40271c7325` (base
`c3fbd398248fa9a63f1f55736c4827bba9bbe591`, head
`2414c045699b30998faf7e081f53200b1efdc3a6`). The original Ubuntu job was
`149135844320`:

| observation | value |
|---|---:|
| run created → Ubuntu job started | 7 s (`12:05:02` → `12:05:09` UTC) |
| Ubuntu job started → completed | 119 s (`12:05:09` → `12:07:08` UTC) |
| pytest | 1,778 passed, 8 skipped, 73.81 s |
| orphan-test-file check | success |

The same run's original macOS job was cancelled. Attempt 2 retained Windows
(`149138701857`, completed `12:12:58Z`) and macOS
(`149138702221`, completed `12:24:11Z`) successes. Ubuntu belongs to attempt 1,
so the two-axis result in attempt 2 is recorded separately from the original
Ubuntu measurement.

The dependent `Required Status Check Gate` run `48547436163` completed at
`12:37:20Z`. Its log records the exact merge SHA, current PR number, and a
successful CircleCI receipt followed by “All monitored spokes succeeded.”
The gate's workflow-run `head_sha` is the protected `dev` workflow-run SHA
(`c3fbd398...`). The receipt's tested PR merge SHA is the separate
`56a990b6...`. The two SHA roles remain distinct.

## CircleCI result and parity

The gate log identifies the public CircleCI App pipeline
`f15ab54a-5ce5-499f-b573-bd8fa0b85933`, workflow
`8f4ed4bd-6003-41c5-ad79-cb0ae020f401`, and job
`4819856d-a3e9-45c7-b4fb-d248587c0535` (`circleci-linux-script-pilot`). The
public v1.1 job record is build #8 and confirms that the protected config SHA
was `c3fbd398...`; the verification step then fetched and checked out the
exact PR merge ref before running tests. The immutable pipeline, workflow, and
job IDs above anchor this measurement. Display-number labels are omitted from
the audit because the public v2 and v1.1 views use different numbering.

| CircleCI observation | value |
|---|---:|
| resource | Docker `small`, 1 CPU / 2 GB, parallelism 1 |
| queued → started | 1.796 s (`12:05:23.794` → `12:05:25.590` UTC) |
| job duration | 144.843 s (`12:05:25.590` → `12:07:50.434` UTC) |
| Insights workflow duration | 148 s |
| Insights credits | 13 |
| test-results API | 1,786 entries: 1,779 success, 7 skipped, 0 failures |

The command was the same `tests/scripts` pytest invocation with JUnit output,
followed by `scripts/check_orphan_test_files.py`. Both records contain 1,786
test entries and zero failures. CircleCI reports 1,779 success and 7 skipped.
GitHub reports 1,778 success and 8 skipped. The seven CircleCI skip names are
the C++ CLI tests requiring a missing `build/piper` or test model. The retained
GitHub log contains only the aggregate summary and the run has no JUnit
artifact, so the eighth GitHub skip name is unidentified in this audit. The
evidence establishes bounded command and scope parity with one environment-
dependent skip difference.

CircleCI's public artifacts endpoint returned zero artifacts for this job;
test results were available through the test-results endpoint. No per-run
network/storage byte or cache-hit measurement was exposed by this read-only
record. The 13-credit value is accounted workflow usage, not remaining plan
capacity or a cost-reduction claim.

## Operational conclusion and limits

This historical run demonstrates one manually enrolled, protected same-repo
Linux receipt with exact merge-ref verification. The current repository state
has no enrolled PR route and no CircleCI status context on open PR heads. The
measurement covers one Linux receipt and the two-axis second GitHub attempt.
The existing
[pilot result](circleci-pilot-results-2026-12-08.md) and
[Phase 0–3 measurements](circleci-pilot-measurements-2026-12-08.md) remain the
source for earlier #7 and sampled GitHub measurements; neither should be
combined with this n=1 historical receipt for a general speed or cost forecast.
