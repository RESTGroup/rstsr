---
name: pr-writeup
description: Write RSTSR pull-request titles and bodies in the house style - a changelog-ready "Changes" part (category bullets, no PR ids) plus a short "Details" part - and open the PR from the developer's fork remote (per-developer; recorded in AGENTS.local.md), never `origin`. Use when opening or editing a PR, drafting a PR description, or preparing a branch for review with gh.
---

# PR writeup

## Workflow

1. Push the branch to the developer's **fork remote** - never `origin`:
   `git push -u <fork> <branch>`. The fork name is per-developer (record
   yours in `AGENTS.local.md`; e.g. `ajz34` on the maintainer's machine); if
   the remote is missing, `git remote add <fork> git@github.com:<you>/<repo>.git`
   once. Never amend or rebase a commit that is already pushed, and never
   force-push, unless the human user explicitly asked for that; after a push,
   fix mistakes with a follow-up commit instead.
2. Read the branch as a whole — `git log --oneline <base>..HEAD` and
   `git diff --stat <base>...HEAD` — and write from the diff, not from memory.
3. Draft the title and the two body parts below. Do not edit `CHANGELOG.md`: it
   is condensed from the merged PR bodies only at release time (skill
   `crate-publish`).
4. Create or edit the PR against the upstream repository, naming the fork as
   the head when it differs from the base repo:
   `gh pr create --repo <upstream-owner>/<repo> --head <fork-owner>:<branch>
   --title "<title>" --body-file -` with a heredoc (or a scratch file you do
   not commit). For later edits, `gh pr edit --body-file -` fails on
   repositories with classic Projects enabled (a GraphQL `projectCards` error
   that leaves the body unchanged) — update through the REST API instead:
   `gh api -X PATCH repos/<owner>/<repo>/pulls/<n> --input <json>`, with the
   body as `{"body": "..."}`.

## Title

Same shape as the commit subject (`<crate>: <summary>`, see skill
`git-commit-coauthor`): lead with the main crate, add a short change-type tag in
parentheses when it helps, keep it to one line.

- `rstsr-core (fix): view-only iteration API`
- `rstsr-native-impl: blocked 2-D iteration for strided elementwise ops`
- `book (dev): add ADR-0008 uninitialized allocation contract`

When several crates change non-trivially, start with the type
(`fix: ...`, `refactor: ...`).

## Body

Two parts, in this order.

### Part 1 — Changes (changelog-ready)

Source material for the release note: at release time the release manager
condenses and rephrases each PR's `# Changes` into minimal `CHANGELOG.md` bullets
(see skill `crate-publish`) with `(RESTGroup/rstsr#NN)` references appended — it
is not pasted into `CHANGELOG.md` as-is. Put the concrete detail here and in
`# Details` so the release entry can stay short while readers follow the PR link
for the detail. Never write `(RESTGroup/rstsr#NN)` yourself; keep internal
references out of the body entirely — tracking codes and local filesystem
locations (absolute or `~` paths, workspace directories) alike — and state the
capability, not the ticket.

Use the CHANGELOG category headings, in this order, dropping empty ones:

`API breaking changes` — `New features` — `Enhancement` — `Documentation` —
`Behavior change` — `Bug Fix` — `Dev infrastructure` — plus the qualifier category
`API breaking changes (user should not feel that)` for breaks only trait
implementors or rare paths can hit.

This list is the common set, not a closed one — when a change genuinely fits no
category, add a heading in the same style and keep the same name when the
category carries into `CHANGELOG.md`.

Category fit:

- `API breaking changes` — a break users feel; put the migration step in the bullet.
- `New features` — an additive capability.
- `Enhancement` — performance, quality, refactor.
- `Documentation` — only when documentation is the substance of this change (a
  doc-page, cheat-sheet, or docstring campaign); incidental docstring updates
  riding along with a feature or fix belong to that feature/fix's section.
- `Behavior change` — an observable change that is not a defect fix.
- `Bug Fix` — a fixed defect (regression, soundness, correctness).
- `Dev infrastructure` — CI, tooling, agent workflow, tracking.

Each bullet is one self-contained release note: present tense, the
function/type/crate named in backticks, what changed and why it matters.
Consolidate related micro-changes into one bullet.

### Part 2 — Details

The few notes a reviewer needs that a changelog reader does not:

- why this design, including the rejected alternative in a clause;
- known caveats, limits, and follow-up work;
- a number or two backing a performance claim;
- companion PRs in sibling repos, related issues;
- at most one line on tests, when it adds confidence.

Budget: a handful of bullets or a short paragraph. Five bullets is already
much; longer material belongs in the commit body or a code comment. When there
is no caveat, rationale, or measurement to report, omit the part.

## Calibration

AI drafts over-report, because they cannot tell what a reader needs; the human
bar is that every line changes what the reviewer does next — look here first,
watch this risk, trust this number. Keep the tone minimal and plain — say what
changed and why it matters, then stop. Lines that only prove the work happened
belong elsewhere:

- a walkthrough of files/functions touched (the diff shows it);
- full verification logs and pass-count matrices (CI shows them);
- an inventory of behavior left unchanged or deferred (silence is fine);
- internal references a reader cannot resolve — tracking codes (`G-038`,
  backlog items, campaign names) and local filesystem locations (absolute or
  `~` paths, workspace or scratch directories);
- local workarounds and shortcuts, current or future ("delegates for now",
  "temporarily serial", "can be optimized later") — give the shipped contract,
  not the scaffolding;
- a summary repeating Part 1.

## Example

A small bug fix, whole body:

```md
# Changes

## Bug Fix

- Fix `index_select` with an empty mask and `bool_select` with an all-false
  mask panicking on zero-size axes; both now return an empty selection.

# Details

- The panic came from `dim_select(axis, 0)` on a zero-size axis; the fix uses
  `dim_chop`.
```

## Attribution

End the body with the Agent/Model block (`PR summarized by`); its format and
registry live in skill `git-commit-coauthor`. Use that block as the PR footer,
rather than a vendor `Generated with ...` footer. This footer identifies the PR
summarizer; it does not replace the complete multi-model `Co-authored-by` block
required in an explicit squash-merge commit body.
