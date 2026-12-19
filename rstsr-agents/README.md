# rstsr-agents

Shared AI code-agent workflow for the RSTSR ecosystem: one directory in the
`rstsr` repository holding the agent instructions (`AGENTS.md`), operational
skills (`skills/`), reference rules (`rules/`), and the architectural decision
records (`adr/`). Every rstsr checkout consumes it through symlinks.

`rstsr-agents/` was the standalone `RESTGroup/rstsr-agents` repository until
2026-12-08; its history was imported into `rstsr` with `git subtree`, and the
old repository is archived. Rationale and the amendment recording the move:
ADR-0001 in `adr/`.

## Repository layout

```
rstsr-agents/
├── AGENTS.md                  # shared instruction entry (read first by agents)
├── README.md                  # this file (human-facing setup; also the skills index)
├── CONTEXT.md                 # documentation and testing vocabulary
├── settings.json              # committed Claude Code baseline (permissions)
├── rules/                     # reference material agents read on demand
│   ├── code-concepts.md       #   rstsr-core types & naming conventions
│   ├── code-style-general-guide.md # general implementation style
│   ├── api-doc-conventions.md #   router to the API rustdoc policy
│   └── testing.md             #   ecosystem testing policy
├── adr/                       # architectural decision records (canonical home)
│   ├── adr-NNNN-*.md          #   published by the book via symlinks, not copies
│   └── deprecated/            #   superseded records (kept for their original rationale)
└── skills/                    # task-dependent instructions (SKILL.md each)
    ├── agent-setup/           #   bootstrap the symlinks (scripts/link.sh) - see "Setup"
    ├── cargo-inst/            #   build / test / doc / fmt / clippy commands
    ├── prelude-conventions/   #   how items reach the prelude / rt:: (member-crate wiring, deviations)
    ├── api-doc-conventions/   #   RSTSR API docstring policy: rstsr-core + user-facing linalg profile (rustdoc, doctests, overload tables); references/api-change-routing.md for public API / device-support changes
    ├── test-core/             #   author parity test + doc test + docstring (+ conventions.md mechanics)
    ├── test-core-issues/      #   regression test for a reported issue (test_issues/)
    ├── test-core-numpy-sync/  #   NumPy test-surface drift detection
    ├── test-device/           #   device-crate testing (entries, symlinks, BLAS conformance bodies)
    ├── api-cheatsheet-conventions/ # RSTSR<->NumPy/SciPy cheat-sheet pages, parity tests, spec-page refresh
    ├── rstsr-faer-py-tests/   #   grade rstsr-faer-py (rstsr_faer.api) against array-api-tests (self-contained scripts/)
    ├── crate-publish/         #   rstsr release via release-plz
    ├── update-ffi-blas/       #   rstsr-ffi binding updates (references/ for all seven crates + lapack checker)
    ├── lapacke-translation/  #   translate/retrofit LAPACK drivers in rstsr-blas-traits (policy: ADR-0009)
    ├── driver-translation-parity/ #  the device twin's mechanical rule: same tree/tiers/flow, exceptions declared (policy: ADR-0013)
    ├── cuda-linalg-translation/    #  translate/retrofit BLAS/LAPACK routines + linalg entries on rstsr-cuda (policy: ADR-0013)
    ├── update-ffi-dlpack/     #   dlpack-ffi binding updates (checker script; check/update modes)
    ├── automated-workflow/    #   main-session orchestration: grill -> implement -> review -> PR/CI
    ├── git-commit-coauthor/   #   commit trailers + attribution (+ coauthor.sh)
    └── pr-writeup/            #   PR title and two-part body (changes + details)
```

## How agents consume this directory

Every checkout carries four gitignored symlinks. Their targets depend on where
the checkout sits:

| Consumer | `.claude` / `.agents` | `CLAUDE.md` / `AGENTS.md` |
| --- | --- | --- |
| `rstsr` root | `rstsr-agents` | `rstsr-agents/AGENTS.md` |
| `rstsr/book` | `../rstsr-agents` | `../rstsr-agents/AGENTS.md` |
| sibling repository (e.g. `rstsr-ffi`) | `../rstsr/rstsr-agents` | `../rstsr/rstsr-agents/AGENTS.md` |
| pack root | `rstsr/rstsr-agents` | `rstsr/rstsr-agents/AGENTS.md` |

`.claude` gives Claude Code skill discovery (`.claude/skills/`) and
`settings.json`; `.agents` is the agent-agnostic equivalent. `CLAUDE.md` and
`AGENTS.md` both point at the shared `AGENTS.md`.

All targets are relative, so a pack directory can be moved or renamed as a
whole. A sibling repository's links contain `rstsr/rstsr-agents`, so that
checkout needs the `rstsr` checkout beside it; there is no separate
`rstsr-agents` clone anymore.

## Setup

### Pack layout (recommended)

Put the repositories as siblings in one folder:

```
rstsr-pack/
├── rstsr/
│   ├── book/
│   └── rstsr-agents/      # this directory
├── rstsr-ffi/
└── (your notes, workspace file, ...)
```

Then run the idempotent bootstrap once per checkout and once at the pack root:

```bash
cd rstsr-pack/rstsr      && rstsr-agents/skills/agent-setup/scripts/link.sh
cd rstsr-pack/rstsr/book && ../rstsr-agents/skills/agent-setup/scripts/link.sh
cd rstsr-pack/rstsr-ffi  && ../rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh
cd rstsr-pack            && rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh
```

Claude Code users can invoke the `agent-setup` skill instead of the script; it
carries the same instructions. The script is idempotent: existing correct
links are skipped, foreign symlinks are re-pointed with a report, and a **real
file** occupying a link name (e.g. your own `CLAUDE.md`) is refused unless
`--force` (which moves it to `<name>.agents-backup`). `--check` dry-runs.
`--source /path/to/rstsr-agents` overrides auto-detection.

Auto-detection looks for `rstsr-agents` in the target, `rstsr/rstsr-agents`,
`../rstsr-agents`, and `../rstsr/rstsr-agents`. Run the script from the
consumer checkout, not from inside `rstsr-agents/`.

### Standalone checkout

A single repository works too. Clone `rstsr` (the agents directory comes with
it) and run:

```bash
git clone https://github.com/RESTGroup/rstsr.git ../somewhere/rstsr
cd ../somewhere/rstsr
rstsr-agents/skills/agent-setup/scripts/link.sh
```

For a sibling repository without the pack layout, point the script at the
`rstsr-agents` directory explicitly:

```bash
../somewhere/rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh \
  --source ../somewhere/rstsr/rstsr-agents --target .
```

Note for standalone use: cross-repo references shrink. `../rstsr/book/` paths
assume the pack layout and will not resolve standalone. Reference-checkout
locations (NumPy/SciPy/array-api clones, used by the test skills) are
per-developer in any layout: record yours in `AGENTS.local.md` (e.g.
`Reference checkouts: /path/to/dir`).

## The ADR corpus

`adr/` is canonical. The book publishes it through tracked symlinks:

- `book/dev/adr/adr-NNNN-*.mdx` -> `../../../rstsr-agents/adr/adr-NNNN-*.md`
- `book/dev/adr/deprecated/*.mdx` -> `../../../../rstsr-agents/adr/deprecated/*.md`

The book build sets `resolve.symlinks: false` so Docusaurus keeps the symlink
path as the document identity. Do not create copies in `book/dev/adr/`; edit
the file in `adr/` and both GitHub and the book update.

Because the same file is rendered by GitHub and by MDX, ADR text must be
MDX-safe: escape `<` and `{` outside code (e.g. `&lt;`), keep inline code spans
on one line, and use absolute URLs for links that do not resolve inside
`book/dev/adr/`. The charter (ADR-0000) records this rule.

To add an ADR, put the file in `adr/` with `sidebar_label` and
`sidebar_position` in its frontmatter, then add the matching `.mdx` symlink in
`book/dev/adr/`. Superseded records go to `adr/deprecated/`, with a dated
deprecation notice and a matching symlink under `book/dev/adr/deprecated/`;
the successor stays in `adr/`.

## Local configuration: the `*.local` convention

Every rstsr repository (and this directory) gitignores the catch-all pattern
`*.local*`. Anything suffixed `.local` is yours alone - safe to create in any
repo directory, never committed. Two uses in this workflow:

- `settings.local.json` - personal Claude Code settings. Drop it **here**, in
  the `rstsr-agents/` directory of the `rstsr` checkout; through the `.claude`
  symlink Claude Code reads it as `.claude/settings.local.json`, and the
  catch-all keeps it uncommitted. The committed `settings.json` is the
  team-wide baseline (a conservative allowlist); extend it locally, not
  globally:

  ```json
  {
    "permissions": {
      "allow": [
        "Bash(npm run build:*)",
        "Bash(gh run list:*)"
      ]
    }
  }
  ```
- `AGENTS.local.md` - per-developer supplement/override at a repository root.
  `AGENTS.md` instructs agents to read it when present.

Anything else personal (notes, scratch configs) follows the same rule: suffix
`.local`.

## Adding a skill

1. New directory `skills/<name>/` with a `SKILL.md` starting from frontmatter:
   ```yaml
   ---
   name: <name>
   description: <one line; this is all other sessions see when deciding to load it>
   ---
   ```
2. Add its line to the skills tree under "Repository layout". Keep skills
   single-purpose and reference each other (`rules/testing.md` is the shared
   policy; `test-core`'s `conventions.md` the shared authoring mechanics)
   instead of duplicating.
3. If the skill ships a script that encodes a registry (e.g. `coauthor.sh`), keep
   the SKILL.md table in sync with the script - the script is authoritative.

Skill changes take effect in already-open agent sessions only after a restart.

## Troubleshooting

- **Skills not discovered** (Claude Code): check your `.claude` symlink resolves -
  `ls .claude/skills/` - and restart the session.
- **Dangling links after moving/renaming a checkout**: the targets are relative
  to the consumer; if the `rstsr` checkout moved relative to the consumer,
  re-run the `agent-setup` script with `--check` there.
- **Links still point at the old standalone checkout**: `../rstsr-agents` no
  longer exists in the pack layout. Re-run the script from each consumer; it
  re-points foreign symlinks and reports what it changed.
- **Book ADR page missing after editing `adr/`**: check the symlink in
  `book/dev/adr/` resolves and that the Pages workflow includes
  `rstsr-agents/adr/**` in its path filter.
- **Agent session wrote scratch files into this directory**: `tmp*` and
  `*.local*` are gitignored here on purpose; move anything worth keeping to
  your notes directory.

## Provenance

Most of this directory is maintained with heavy AI assistance. Provenance uses
the form appropriate to the artifact: an HTML comment on a new or regenerated
agent-facing file where present, ADR frontmatter, and commit attribution. The
ADR files and the skills were imported with their history from the former
standalone `RESTGroup/rstsr-agents` repository. The emails in
`skills/git-commit-coauthor/` are conventional attribution addresses, not
contact points.
