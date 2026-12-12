# CircleCI exact-enrollment rollout runbook

This document describes a read-only, default-off rollout for the single Linux
`tests/scripts` lane. GitHub Actions remains required and authoritative. CircleCI
is never enrolled, triggered, or granted credentials by this runbook.

It supersedes only the operational rollout instructions in
[`circleci-pilot.md`](circleci-pilot.md); the older document's pilot measurements
and historical evidence remain historical records and are not current approval.

## Current evidence and limits

The implementation baseline is protected `dev` at `2b195bda`. The preflight CLI
is the merged `scripts/preflight_circleci_enrollment.py` implementation from the
exact-enrollment review change. It consumes a selected CircleCI pipeline id and
reads the current PR tuple and CircleCI receipt through the existing verifiers;
it does not accept caller-supplied receipt JSON.

The latest exact-head native baseline recorded for the rollout is [Scripts Tests
run 48999988697](https://github.com/ayutaz/piper-plus/actions/runs/48999988697)
on [PR #1198](https://github.com/ayutaz/piper-plus/pull/1198):

| Evidence | Result |
| --- | --- |
| Ubuntu `Scripts Tests` | 2,032 passed, 10 skipped, 0 failed |
| Ubuntu test runtime | 70.80 seconds (hosted log) |
| JUnit artifact | 2,042 tests, 10 skipped, 0 failures, 0 errors |
| Artifact digest | `sha256:5c18069f1a03b1b5220ffd49ef5e027af67fdbb1a31fffac4681edc31fbbe49a` |
| Artifact expiry | 2026-12-19T16:52:08Z |

Historical queue measurements are evidence, not a speedup claim: seven Ubuntu
Scripts Tests samples had 60m50s–89m20s queue proxy time (median 77m16s) and
92–128s runtime. The historical CircleCI pilot sample had approximately 1.8s
queue and 145s runtime, but it is only a small sample and does not prove Free
plan capacity, credits, or a production speedup.

Free-plan availability, remaining credits, App Checks integration, and CircleCI
project settings are not verified. Read-only GitHub/CircleCI GETs are allowed;
no CircleCI trigger, enrollment, or settings change is allowed until Free-plan
capacity and App permissions are confirmed separately by an administrator.

## Two independent provenance axes

Enrollment requires both axes; neither is sufficient alone.

1. GitHub canonical tuple: read the current open same-repository PR, protected
   `dev` ref, exact `refs/pull/<number>/merge` ref, and merge commit parents.
   Require ordered parents `[current_dev_sha, pr_head_sha]`. A stale PR payload
   `base.sha` is ignored when the canonical live refs and parents corroborate;
   an absent/changed merge ref, a fork, an ambiguous PR, or a moved tuple blocks
   the plan.
2. CircleCI receipt: use the fixed protected-dev config and the allowlisted
   `circleci-pr-merge-ref-pilot` / `circleci-linux-script-pilot`. The typed
   receipt must bind project, workflow, job, pipeline, config source hash,
   checkout merge SHA, PR number, test-result pages, and completion time. JUnit
   scope must be non-empty with at least one pass and zero failures/unknown
   results.

The receipt is collected with the existing `collect_receipt` and evaluated by
`decide_route`; raw JSON cannot be substituted for a live receipt.

## Safe sequence

Run from a protected-dev checkout whose `HEAD` is the current canonical base.
Every read is bounded and GET-only until an administrator separately approves a
CircleCI pipeline trigger.

1. Record the current PR number/head, current `refs/heads/dev`, merge-ref SHA,
   ordered merge parents, and the native GitHub Actions baseline. Re-read all
   values immediately before using a receipt.
2. Confirm the PR is same-repository, open, non-draft, targets `dev`, and has no
   conflicting tuple. Do not use PR-authored workflow/config policy as the trust
   source.
3. Validate the CircleCI config source from the canonical Git object:
   `git show <current_dev_sha>:.circleci/config.yml`. Do not hash arbitrary
   dirty-checkout bytes.
4. If Free-plan capacity and App permissions are independently confirmed, an
   administrator may trigger exactly one `circleci-pr-merge-ref-pilot` pipeline
   with the exact PR number/base/head/merge tuple. Do not put credentials in PR
   code, and do not trigger from a fork or arbitrary branch.
5. Run the protected-dev preflight with the exact merged CLI shape from the
   repository root (module form preserves the `scripts` package import):

   ```bash
   python -m scripts.preflight_circleci_enrollment \
     --repo-root "$PWD" \
     --head-sha "$PR_HEAD_SHA" \
     --pipeline-id "$CIRCLECI_PIPELINE_ID"
   ```

   `GITHUB_TOKEN` is read from the protected workflow environment; it is not
   printed or persisted. The output is `awaiting`, `blocked`, or `verified`.
6. Only `verified` permits an administrator to consider adding the exact merge
   SHA to `CIRCLECI_TRUSTED_MERGE_SHAS`. Enrollment remains a separate manual
   settings action; this runbook never performs it. The GitHub matrix then keeps
   Windows/macOS on Actions and may omit only the exact Ubuntu lane for that
   exact merge SHA.
7. Re-read the PR tuple and required-gate evidence after any canary enrollment.
   A mismatch of the verified live refs/merge parents blocks; a stale PR payload
   `base.sha` alone is not authoritative and is handled by the canonical merge
   parent check. A missing/invalid receipt fails or remains pending; removing the
   allowlist variable does not itself create a new Ubuntu run or promise an
   automatic fallback. Native GitHub remains the required authority.

## Merge movement, rollback, and retry limits

If `dev`, the PR head, or the merge ref moves at any point, abort and discard the
candidate report. Do not reuse a receipt from the previous tuple. A controlled
disposable same-SHA `reopened` canary may be considered only after an explicit
review: re-read the live merge SHA immediately after reopening, and abort/clear
the canary if it changes. A fresh synchronize produces a new SHA and invalidates
the previous receipt. A full rerun with changed variables is unproven; a partial
rerun cannot restore a previously absent Ubuntu lane.

Rollback is intentionally small and reversible:

- remove the exact merge SHA from the administrator-controlled allowlist;
- verify the GitHub three-axis matrix is restored and required-gate reports
  native GitHub status;
- leave CircleCI workflow definitions and GitHub rulesets unchanged;
- do not cancel or retry unrelated workflows.

There is no automatic merge, status write, dispatch, label/Issue operation,
release, publication, or billing action in this rollout.

## Review checklist

- [ ] Current protected `dev` SHA and PR tuple were independently re-read.
- [ ] Merge parents are exactly `[dev_sha, pr_head_sha]`.
- [ ] CircleCI config hash is from the canonical Git object.
- [ ] CircleCI App/project/workflow/job identity is allowlisted.
- [ ] Receipt test scope is non-empty, complete, fresh, and failure-free.
- [ ] Free-plan credits and App permissions were verified by an administrator.
- [ ] Any enrollment is manual, exact-SHA, default-off, and reversible.
- [ ] Native GitHub required checks remain authoritative.

## Canary comparison worksheet

For any reviewed disposable canary, compare both providers end to end rather
than comparing a green summary:

| Field | GitHub Actions | CircleCI | Required comparison |
| --- | --- | --- | --- |
| Queue | workflow/job created and started timestamps | pipeline/workflow/job timestamps | record both queue intervals; do not infer speed from one sample |
| End-to-end | run start/completion and conclusion | pipeline/workflow/job completion and conclusion | same exact merge SHA and comparable scope |
| Tests | JUnit/test-result identifiers and totals | CircleCI JUnit identifiers and totals | names, pass/fail/skip counts, and failure text must be reviewed |
| Skips | test name + skip reason | test name + skip reason | every skip is compared; missing tests are not parity |

The historical hosted baseline above is pre-merge evidence. Its exact merge
commit was `5d793c5f04441791be9a121c931d8f87316ac6e9`; it is not a same-SHA
CircleCI proof for the new canary. Record the actual current merge SHA for every
comparison and retain the JUnit artifact digest/expiry with the worksheet.
