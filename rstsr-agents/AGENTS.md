# RSTSR Project

RSTSR: an n-dimensional rust tensor toolkit (common name), REST rust-based electronic structure toolkit subproject for tensor support (formal name).

## Ecosystem map

This file is shared across the rstsr repositories by symlink to `rstsr-agents/` in the `rstsr` repository (setup: see `rstsr-agents/README.md`). Depending on the checkout you are working in:

- `rstsr` - the core workspace: `rstsr-core` (tensor types, storage, device traits, naive and faer reference devices), `rstsr-common` (errors, dimension types), `rstsr-dtype-traits`, `rstsr-blas-traits`, `rstsr-linalg-traits`, `rstsr-sci-traits`, `rstsr-native-impl` (rayon reference impl), `crates-device/` (OpenBLAS, MKL, BLIS, AOCL, KML, Accelerate, CUDA, HIP backends), `crates-plugin/rstsr-tblis` (einsum plugin); the documentation project is in `book/` (developer docs under `book/dev/`, online: https://restgroup.github.io/rstsr/).
- `rstsr-ffi` (sibling repo) - FFI bindings to C BLAS/LAPACK libraries (`rstsr-openblas-ffi`, `rstsr-mkl-ffi`, `rstsr-lapack-ffi`, ...).
- `dlpack-ffi` (sibling repo) - standalone DLPack (dmlc/dlpack) FFI bindings: a types-only crate generated from its vendored `header/dlpack.h` by `scripts/bindgen.py` (hand-written additions: the test suite), kept free of references to the other repos here. Updated via skill `update-ffi-dlpack`.
- `rstsr-agents/` (inside `rstsr`) - the shared agent instructions, skills, rules, and ADRs (`adr/`); formerly the standalone `RESTGroup/rstsr-agents` repository, archived on 2026-12-08.

Reference checkouts (NumPy/SciPy/array-api clones used by the test skills) live at a per-developer location, not a fixed one: record yours in `AGENTS.local.md` (e.g. `Reference checkouts: /path/to/dir`); if a skill needs one and it is neither recorded nor resolvable, ask the user. `../other-repos/` is only the maintainer's example. Other cross-repo paths (e.g. `../rstsr/book/` for the book from a sibling checkout) assume the standard pack layout (all repositories in one folder); in a standalone checkout, adjust accordingly.

## Important notices to AI code agent

- **Local configuration**: This file (`AGENTS.md` / `CLAUDE.md`) is always read first. If `AGENTS.local.md` or `CLAUDE.local.md` exists at the current repository root, read it as well: it supplements this file, and where explicitly stated, overrides it. It is per-developer and gitignored.
- When writing or reviewing rstsr-core (and trait/device crate) internals, read `rstsr-agents/rules/code-concepts.md` first.
- **Git commit rule**: Please follow skill `git-commit-coauthor` when git commit or opening PRs, and skill `pr-writeup` for PR titles and bodies. Code agent is not supposed to automatically commit codes, even given enough permissions (unless user explicitly instructs in session).
- **Changelog is release-time only**: do not edit `CHANGELOG.md` in feature, fix, or documentation PRs; the changelog is assembled only when a release is cut. Put changelog-ready notes in the PR body (skill `pr-writeup`).
- **Write in English**: The user may interact in any language (Chinese, English, for example). As AI agent, communicate in the same language as the user. However, code, code comments, documentation, and commit messages should always be in English.
- **Code comments be concise and descriptive, not explanatory**: In many situations, code can explain itself. Some AI models can be too verbose in code comments if no harness restrictions. Make comments concise. Limit non-docstring comments to 1-2 lines, no more than 4 lines; break this rule unless very necessary. Docstring are for API callers; detailed docstring is better, but do not expand explanation on algorithms and techniques in docstring comments.
- **Create new branch for edits**: Except for trivial edits (typo, formatting) or version release commits, create a new branch for any edits. Do not commit to main branch directly. This applies to rstsr (including its `book/` and `rstsr-agents/` directories) and rstsr-ffi.
- **Automated implementation workflow**: When the user explicitly requests an automated/autonomous session or the grill -> implement -> review -> PR workflow, load skill `automated-workflow`: the main session plans and orchestrates workers that start in fresh contexts for design grilling, implementation, review, PR delivery, and CI repair. Local `AGENTS.local.md` instructions select models and control commit/push/merge authorization; neither the skill nor local configuration alone starts an automated session.
- **Large files**: If you find large or bulky files in a published repository — especially ones that are or would be handled via `.gitignore` — do not act on your own: ask the user. Whether such files stay ignored, get tracked (possibly via Git LFS), or get deleted is the maintainer's decision.

## Developer resources

- **Setup** (new checkout or broken/dangling links): skill `agent-setup` bootstraps the `.claude` / `.agents` / `CLAUDE.md` / `AGENTS.md` symlinks - run `rstsr-agents/skills/agent-setup/scripts/link.sh` from the `rstsr` checkout, `../rstsr-agents/skills/agent-setup/scripts/link.sh` from `book/`, or `../rstsr/rstsr-agents/skills/agent-setup/scripts/link.sh` from a sibling repo (the script auto-detects these layouts; see its `SKILL.md` and `rstsr-agents/README.md`).
- **Skills** (operational how-to): `rstsr-agents/skills/`, reached from any repo through your `.claude` (Claude Code) or `.agents` symlink. The full index (one line per skill) is the tree in `rstsr-agents/README.md`; each `SKILL.md` frontmatter description states when to load it. Load the matching skill before a recurring task - build/test, test authoring, API docstrings, commit/PR writing, release, FFI updates.
- **Rules** (reference material, under `rstsr-agents/rules/`): `code-concepts.md` - core types and naming conventions; `code-style-general-guide.md` - general implementation style; `api-doc-conventions.md` - router to skill `api-doc-conventions`, the RSTSR API docstring policy for rstsr-core and the user-facing linalg profile; `testing.md` - the ecosystem testing policy (categories, placement, regression mandate, CI tiers; terminology in `rstsr-agents/CONTEXT.md`).
- **ADRs** (architectural decisions, the "why"): `rstsr-agents/adr/` (`adr/adr-0012-entry-binary-test-matrix.md`, ...) - the canonical corpus; the book publishes it through symlinks from `book/dev/adr/` rather than copies. Every new ADR adds its `book/dev/adr/adr-NNNN-*.mdx` symlink in the same change; CI only rejects broken links, so a missing link silently drops the ADR from the published book. Superseded records move to `adr/deprecated/`. Other dev docs remain in `book/dev/` (online: https://restgroup.github.io/rstsr/).

## Notices to human developers

This project is currently not fully-driven by AI. At current time (2026/08), we notice the strong potential of AI, but we feel this is not fully proven for maintaining such kind of project. We will
- allow full AI usage (weak or no manual review) in testing, FFI binding or C-code translation.
- allow partial AI usage (with manual review) otherwise; we do not seek 100% human involvement, use AI for real but not against AI or treat AI as god.

For setup (symlinks, standalone checkouts, local configuration), see `rstsr-agents/README.md`.
