# Code Style General Guide

- **Prefer duplicate_item over macro_rules**: Using crate duplicate usually equilvant to macro_rules, but better identation and IDE support.

- **Limit or no temporary names**: 
  - Do not reference files that are at local directory, or git untracked temporary files. But git tracked files of rstsr (including `rstsr-agents/` and `book/`) are allowed.
  - Do not reference temporary decision, plan, probe, wave or task IDs (not only "decisions"), and do not reference `rstsr-improve-trajectory` or other AI logs. ADR numbers or existing skills/rules are allowed; any other case states the reason in very short plain language. This holds for code comments, module docs and commit messages alike.

- **On fallible function**:
  - For public and non-utility functions, especially tensor operations, use `<func>_f -> Result<...>` suffix for fallible functions. If function have no `_f` suffix, they are generally not failable (panic by something like `<func>_f().rstsr_unwrap()`).
  - For utility or functions, can be free (since user usually do not touch them), just be careful.
  - Not using `try_` or other prefix/suffix.
  - If docstring needed and both fallible/infallible functions, doc the infallible one, and let the fallible reference there. 
  - Prefer `rstsr_assert_eq!/rstsr_assert!` for comparasion and simple branch-condition, than `rstsr_raise!(...)?`, than `return Err(rstsr_error!(...));`.

- **On placement of docstring**: Weaken module-level docstring, enhance struct/function docstring. Long module docstring may still be needed, but that's the case if long background or concept required; in other cases make module-level docstring short or even one-liner.

