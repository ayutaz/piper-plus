# CircleCI Linux pilot result (2026-12-08)

This is the first bounded manual CircleCI run for the default-off pilot. It used
the remote branch `ci/circleci-pilot`, exact revision `da29223dbfac0c27ac5d37b37b728ae35c26db11`,
and parameter `run_circleci_pilot=true`. GitHub Actions remained unchanged and
required.

## Attestation

| Object | Value |
|---|---|
| CircleCI pipeline | `675ac7cb-e54e-4a67-94f3-3852f92775e5` |
| Workflow | `dfb06b63-80c0-4637-b2ff-331e684983f1` (`circleci-opt-in-pilot`) |
| Job | `7a2ea595-388c-431e-a013-1ca52568d741` (`circleci-linux-script-pilot`) |
| Revision | `da29223d` (full SHA above) |
| Outcome | succeeded |
| Resource | CircleCI Free, Docker `small` |

The [CircleCI pipeline #7](https://app.circleci.com/pipelines/github/ayutaz/piper-plus/7)
public/API and authenticated CLI records agree on the branch, revision, workflow, job,
and successful outcome. No release, publish, context, secret, artifact, rerun, or
required-status operation was performed.

## Security / fork settings (read-only)

The CircleCI project settings reported `is_oss=true`,
`enable_building_fork_prs=false`, `can_pass_secrets_to_fork_pr_jobs=false`,
`can_set_github_status=true`, `is_build_prs_only=false`, and
`enable_auto_cancel_redundant_workflows=false`. No project setting was changed.
The pilot therefore does not attest external fork coverage; GitHub Actions remains
responsible for that policy. A future fork trial would require separate admin approval
and an explicit review of project secrets, contexts, OIDC grants, and network access.

The exact SHA also received the legacy GitHub status
`ci/circleci: circleci-linux-script-pilot` with success, while GitHub `check-runs`
contained no CircleCI App entry. This is useful provenance, but it is not sufficient
evidence for a required rule or provider integration.

## Timing

| Phase | Duration / timestamp |
|---|---:|
| Queue proxy (queued_at → started_at) | 2.485 s |
| Environment setup | 19.692 s |
| Checkout | 5.793 s |
| Dependency install | 42.024 s |
| `tests/scripts` + orphan gate | 94.935 s |
| JUnit test-results upload | 0.292 s |
| Job runtime | 163.202 s (2m43s) |
| Workflow wall time | 2m46.6s (CLI rounded 2m47s) |

The job used the existing direct pytest command and Linux orphan gate. The bounded
timeouts were not reached.

## Test results and cost

The uploaded JUnit report contained 1,671 test entries: **1,664 success, 7 skipped,
0 failures**. The seven skips are existing build/piper/test-model guard cases (the
local macOS extra skip is the GNU-binutils-dependent readelf guard); the job itself
succeeded and no new failure was introduced by the pilot.

CircleCI Insights accounted **14 credits** for this workflow (`credits_used: 14`,
workflow duration 167 seconds). This agrees with the small-resource estimate of about
13.6 credits after plan-specific accounting. The account dashboard showed 30,000
credits/month, 4 credits used before this run, and zero network/storage usage. The
remaining OSS quota is not exposed by the public usage endpoint, so 14 is accounted
workflow usage, not a claim about remaining billing allocation.

For scale context only, applying 14 credits to the observed 130 Scripts Tests runs in
the seven-day sample gives `14 × 130 ÷ 7 × 30 ≈ 7,800` credits/month under a
one-build-per-run scenario. At 14 credits/job, capacity floors are approximately
7,142 jobs/month at 100k credits, 14,285 at 200k, 21,428 at 300k, and 28,571 at
400k, before logs, storage, duplicates, or reruns. These are arithmetic scenarios,
not a contracted forecast.

## Comparison boundary

This proves the opt-in CircleCI Linux job and its test-results path. The same-head GitHub
workflow-dispatch run `48018692023` also succeeded on `da29223d`; its Linux job recorded
approximately 2h12m23s created→job-start queue proxy, 5s checkout, 4s setup/cache,
24.4s install, 64.98s pytest (`1,663 passed, 8 skipped`), 1.1s orphan gate, and a
109s job wall time. CircleCI recorded 2.485s queue, 5.793s checkout, 19.692s setup,
42.024s install, 94.935s tests+orphan, and 163.202s job runtime. CircleCI was slower
for this n=1 sample, while its observed queue was much lower; cache/image/runner
differences and GitHub's scheduling proxy prevent a general performance conclusion.
The GitHub PR checkout/ref semantics and CircleCI branch checkout are recorded as
separate provenance evidence, not assumed identical from the SHA alone.

## Rollback / next stage

The pilot can be disabled by setting the parameter false (the default) or by reverting
the pilot config through the draft PR; after a squash merge, rollback should revert the
resulting squash commit rather than refer to a pre-squash commit. No GitHub required
context or release path depends on it. Stage 8 should compare this result with the
[same-SHA GitHub workflow-dispatch run 48018692023](https://github.com/ayutaz/piper-plus/actions/runs/48018692023),
confirm account usage, and decide whether another single manual sample is justified;
it must not enable schedules, all-PR mirroring, or required status without a separate
approval.

## Future Gate integration design (Phase 8, not implemented)

If a required provider gate is considered later, evaluate these in order:

1. A protected-default-branch evaluator remains the final authority.
2. The provider result must match the exact head SHA under an independent provider policy;
   a PR merge ref or an unrelated branch run is not accepted.
3. The source must be an approved CircleCI GitHub App integration or verified API
   project/definition/job identity, not a legacy status context alone.
4. The expected workflow and job must succeed. Old/superseded, absent, failed, timeout,
   and canceled results all block the provider gate.
5. The test-scope manifest must be parity-checked against the GitHub job before treating
   the result as equivalent.
6. An event/timer reevaluation must have a bounded fallback to GitHub Actions completion
   on the same exact SHA; no automatic approval or merge is implied.

No ruleset, branch protection, required context, or admin setting is changed by this
pilot. Any Phase 8 adoption requires a separate review and approval.
