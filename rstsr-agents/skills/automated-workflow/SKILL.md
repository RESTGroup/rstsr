---
name: automated-workflow
description: Orchestrate an explicitly requested automated RSTSR session through planning, agent-to-agent design grilling, delegated implementation, independent review and triage, PR delivery, and CI repair. Use when the user requests autonomous development, parallel-worktree automation, or the grill -> implement -> review -> PR workflow. Local instructions select models and authorize any commit, push, or merge.
---

# Automated workflow

Run a main-session orchestrator and delegated workers that start in fresh
contexts. A grill-answer worker may continue into implementation only as
Section 3 describes. This skill defines the engineering gates; it does not
grant permissions. Explicit user instructions and repository policy always
take precedence.

Activation requires an explicit user request for an automated/autonomous
session or this workflow in the current conversation. A task's size, available
permissions, local configuration, or a bare "continue" does not activate it.
Outside that request, use the repository's normal human-in-the-loop workflow.

## Authority and roles

- The main session owns the specification, architecture, task decomposition,
  dispatch, integration, maintainer communication, and final delivery decision.
- Delegate primary implementation, debugging, and review. The main session may
  inspect code, run checks, integrate results, and make localized final edits;
  substantial final edits go back through implementation and review.
- Read `AGENTS.local.md` at the repository root and, in a pack layout, at the
  pack root. Local instructions provide model routes, log locations, worktree
  allocation, and any standing authorization for commits, pushes, PRs, or
  merges. Without that authorization, prepare the work and stop before the
  restricted action.
- Keep local paths, scratch repositories, decision logs, and session scaffolding
  out of tracked files, commits, PR descriptions, and public comments. Public
  artifacts must contain the relevant technical evidence themselves.
- Releases, publishing, direct pushes to the default branch, force-pushes,
  destructive operations, and branch-protection bypasses require their own
  explicit authorization; this workflow never implies them.

## Maintainer communication

Make reversible technical decisions without interrupting the maintainer. Use an
ordinary session message and the configured local decision log, not an
interactive question prompt, for a non-blocking uncertainty. Record:

- the decision and alternatives considered;
- the chosen default and rationale;
- confidence, risk, and evidence still missing;
- the condition that should trigger reconsideration.

Prefix concise session notices with `[Decision]` for a non-blocking choice,
`[Maintainer attention]` for an important unresolved risk, and `[Blocked]` when
work cannot safely proceed. Also record the latter two in the local log.

Stop for a decision only when proceeding would be unsafe or irreversible, when
instructions conflict, or when mutually incompatible public/API/numerical
contracts cannot be resolved from available evidence. A failed merge gate does
not require stopping all work: continue useful diagnosis, leave the PR
unmerged, and notify the maintainer.

## 1. Frame and plan

1. Convert the request and originating issue into a working specification:
   intended behavior, explicit non-goals, public compatibility constraints,
   acceptance checks, and risk areas. The maintainer's request plus this
   specification is the review spec when no separate issue exists.
2. Record the base commit, branch, worktree, owned paths, and planned delivery
   target. Start from a clean, verified state and never overwrite unrelated
   changes.
3. Use a planning worker for a non-trivial task. Ask for ordered milestones,
   dependencies, test strategy, and likely failure modes. The main session
   reconciles the proposal with current code and owns the resulting design.
4. Split work into independently testable tasks. State which tasks may run in
   parallel and which share mutable state. A feature may use different workers
   for design, tests, implementation, and optimization.

Every delegation must include the relevant specification, base and branch,
working directory, allowed scope, applicable skills/rules, validation commands,
and prohibited actions. Require a result containing changed files, tests and
their outcomes, unresolved concerns, and any deviation from the requested
scope. A worker's report is evidence to inspect, not proof by assertion.
For model-selectable workers, apply the local role preferences and explicitly
pass the selected live provider/model route; record any fallback.

### Architecture and agent records

The main session may write ADRs and agent-documentation changes directly, with
delegated research or review when useful. Choose the lightest artifact that
preserves the decision:

- Write an ADR only for a significant, hard-to-reverse decision that needs its
  alternatives and rationale preserved. Follow `adr/adr-0000-charter.md`:
  append a dated amendment or supersede an accepted decision rather than
  silently rewriting its history, and add the required book symlink.
- Use a rule for durable operational policy and a skill for a repeatable
  procedure. Keep `AGENTS.md` to concise always-on obligations and pointers.
- Keep routine implementation, reversible task-local choices, and review notes
  in code, tests, the PR, or the local decision log. Not every feature, bug fix,
  refactor, or lesson warrants an ADR or an agent-rule/skill/`AGENTS.md` update.

## 2. Grill the design

Use agent-to-agent design grilling before substantial implementation. This is
not the interactive `grilling` skill, which deliberately waits for user
answers.

1. A question-generation worker attacks the design: ambiguous contracts, API
   compatibility, shape/layout/dtype/device edge cases, numerical correctness,
   performance claims, error handling, testing blind spots, and scope creep.
   Use bounded scouts for independent fact finding when useful.
2. A planning-strength worker answers each question against repository evidence
   and recommends a resolution. Dispatch it read-only. Do not ask the maintainer
   to supply facts that agents can inspect.
3. The main session adopts, revises, or rejects each recommendation. Record
   consequential choices and uncertainties in the decision log. Repeat only
   when a serious design question remains unresolved; otherwise proceed.

The grill is complete when every question has an evidence-backed disposition
and every unresolved item is either safe to defer or visible as a blocker.

## 3. Implement and verify

For a bounded task whose grill is complete with no blocking item and whose
recommendations the main session adopts without material revision, default to
continuing the read-only grill-answer worker into implementation. The
continuation is a new delegation carrying the adopted per-question dispositions,
not an uninterrupted answer-and-implement turn. Keep question generation
separate from implementation. Use a fresh implementation worker otherwise,
including when the answer context is too long, the answer route does not fit
the local preference order for implementation, or the worker defends its
original answer against new evidence. Every review stage (Section 4) uses fresh
workers.

1. Select workers by the capabilities required by each step. Discover the exact
   available provider/model routes rather than assuming names. Apply the local
   preference order; record a fallback or routing failure once and continue
   with the next authorized route.
2. Give each worker one coherent task and one write owner. Use separate
   worktrees for concurrent branches; never let two workers edit the same
   checkout concurrently. The main checkout is for orchestration and
   integration, not a third parallel implementation stream. By default, use at
   most two parallel implementation worktrees; local instructions may override
   this cap.
3. Follow the task-specific skills and testing policy. Bug fixes require the
   mandated regression test. New numerical behavior needs correctness evidence
   and relevant edge cases; optimization claims need a reproducible baseline
   and comparison.
4. Inspect the actual diff. Run formatting, targeted tests, and the broader
   checks warranted by the affected surface. Compare suspicious failures with
   the base when necessary before calling them pre-existing or flaky.

Implementation is complete only when the acceptance checks pass. If a check
fails or cannot be run, record the exception with evidence and immediately
issue `[Maintainer attention]`; safe work may continue, but the exception blocks
automatic merge. Do not hide a failure by weakening a test, removing coverage,
or expanding the task without updating the specification.

## 4. Review, triage, and fix

Pin the fixed point and review the complete three-dot diff. Use the
`code-review` Standards and Spec axes when available, with fresh reviewers;
the main-session specification supplies the Spec source when no issue exists.
By default, one fresh proposal reviewer covers both axes and reports separate
Standards and Spec sections, each with its own findings or explicit PASS. Use
separate workers for unusually large or high-risk diffs, or when an independent
second opinion is needed. This shares diff reading, not a review stage:
re-review, triage, and delta review retain their freshness requirements.
Run proposal, re-review, and triage at `xhigh` reasoning effort, falling back to
`max` when `xhigh` is unavailable; discover the selected route's supported
values rather than assuming them.

1. **Propose:** an independent review worker reports actionable findings with
   file/line evidence, impact, and a suggested validation or fix. Keep
   documented-standard violations separate from judgement calls.
2. **Re-review:** a fresh worker using the main session's model role challenges
   the findings. Remove duplicates, false alarms, taste-only requests, and
   changes outside the specification. Preserve a finding when evidence remains
   plausible; do not discard it merely because a fix is inconvenient.
3. **Triage:** assign each retained finding a severity and fix confidence:

   | Severity | Meaning |
   | --- | --- |
   | Critical | Security, soundness, data loss, irreversible operation, or broad wrong-result risk |
   | Major | Common correctness/API regression, missing required behavior, or serious test gap |
   | Medium | Limited behavioral defect, important convention breach, or incomplete evidence |
   | Low | Small maintainability, documentation, or style improvement |

   Fix confidence is `high`, `medium`, or `low`, and describes confidence in
   both the diagnosis and proposed remedy. Keep priority separate when several
   findings share a severity.
4. **Resolve:** delegate accepted fixes and their tests. The main session reads
   every review note and checks its disposition proportionately: inspect every
   accepted or rejected finding, and reproduce or independently verify serious
   findings rather than trusting reviewer consensus.
5. Account for every finding as `fixed`, `rejected with evidence`, or `deferred
   with maintainer visibility`. A deferral never silently converts into a pass.
   Record the exact display model names of the proposal reviewer, re-reviewer,
   and review-fix implementers for commit attribution.

Notify the maintainer when a Critical/Major finding remains unresolved, or a
Medium finding has a low-confidence diagnosis or remedy that the main session
cannot resolve. Such an item blocks automatic merge. Limit the default to two
full review cycles;
new serious findings after the second cycle block automatic merge and are
reported instead of creating an endless loop. Post-review code changes receive
a delta review; substantial changes restart review.

Reviewers and grilling workers may use nested scouts when the runtime permits.
If nested delegation fails, immediately notify the maintainer and record it.
The main session must replace the missing work with fresh root-level workers;
an unavailable nested review is not a successful review.

## 5. PR, CI, and merge

1. Follow `git-commit-coauthor` and `pr-writeup`. Review the final branch diff
   and commit list before opening or updating the PR. Keep the specification,
   review outcome, and test evidence current. Commits containing review-driven
   edits credit the proposal, re-review, and fix models as applicable; the final
   squash commit credits every distinct contributing model and always names the
   main-session model.
2. Watch the required checks for the exact PR head. Classify failures as
   introduced, base/pre-existing, flaky, or environmental only with evidence.
   Delegate focused CI fixes and review their diffs. Use at most three CI-fix
   rounds by default; after that, leave the PR unmerged and notify the
   maintainer with the current evidence.
3. Treat automatic merge as a checklist, not a feeling. Every condition must
   hold:
   - explicit session or local authorization covers this repository and merge;
   - the diff implements the specification without unreported scope changes;
   - every review finding has an accounted disposition and no unresolved
     Critical/Major or low-confidence Medium item remains;
   - acceptance checks and all required CI checks pass on the exact head;
   - any post-review change has its required delta review and validation;
   - the PR is mergeable through normal branch protection, with no release,
     publishing, direct-default-branch, force-push, or administrative action.
4. Prefer squash merge; use merge/rebase only for an important, documented
   reason. For squash, set the subject and body explicitly and match the
   verified head rather than relying on GitHub's generated body:
   `gh pr merge <n> --squash --match-head-commit <sha> --subject <subject>
   --body-file <file>`. End the body with the complete `Co-authored-by` block,
   including the main-session model, implementation/fix models, proposal
   reviewer, and re-reviewer if any. Include each distinct model once, use
   registry-recognized display names, and do not amend earlier commits merely
   to add later reviewers. Reuse the PR body's `Changes` and `Details` sections
   for the squash body, replacing the PR-summary footer with that trailer block.
   After merging, leave a comment stating the head SHA and that the code agent
   merged automatically after the configured review and CI gates passed; invite
   maintainer follow-up. Report the merge and any residual low-risk notes in the
   main session.
5. If any gate fails, keep the PR open, put the reason and recommended next
   action in the session and local log, and continue only work that remains
   safe. Never merge to silence a red or uncertain gate.

Before finishing, collect all worker results, verify the final diff and checks,
and give the maintainer a concise account of the delivered state, decisions,
review dispositions, and remaining risks.
