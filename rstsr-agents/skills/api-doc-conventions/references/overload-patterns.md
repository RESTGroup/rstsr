# Overload documentation patterns

Use this reference before reworking an overloaded anchor. It refines core skill
§6; it does not create a second call-form presentation or a requirement to show
one example per overload.

The three documentation roles are distinct:

- **Canonical forms** answer what inputs are accepted and which semantic forms
  differ.
- **Parameters and Returns** answer ownership, shape, defaults, and results.
- **Examples** answer behavior that is difficult to infer from the forms alone.

Comprehensiveness means every semantic form and difference is documented.
Executable `doc_draft` coverage may exercise every spelling without displaying
every spelling as a rustdoc example.

## Pattern selection

| Label | Pattern | Use when | Canonical presentation | Visible example budget |
| --- | --- | --- | --- | --- |
| `O0` | Simple | One semantic form, even if Rust generics accept several data representations | No overload section; Parameters and Returns suffice | One common example |
| `O1` | Parameter-level | One operation with mild axis/count/dtype argument variation and no result-kind change | A single `Overloads:` sub-bullet under the owning parameter | One common example; add one only for a distinct order/shape result |
| `O2` | Semantic call forms | Two or more tuple/argument-group forms select behavior | One `# Call forms`; Parameters no longer repeat the enumeration | One common example plus behavior-specific examples |
| `O3` | Signature table | Exact Rust input/output signatures add information, especially ownership or device defaults | One `# Overloads Table`, grouped by semantic result; no `# Call forms` or `# Overload List` repeating it | Representative examples for each distinct result/ownership behavior, not every signature |
| `O4` | Behavior-heavy | Indexing or another API has outer argument containers and many element kinds with nonlocal behavior | `# Call forms` for outer containers; Parameters for element kinds; elaborated examples own nonlocal behavior | Keep examples for broadcasting, masks, placement, order, or other distinct semantics |
| `O5` | Ownership-heavy family | Forms differ in borrowing, consumption, mutation, cloning, or result ownership | Use `O2` or `O3` for forms; more than one full-tier anchor is allowed when ownership contracts differ | Each full-tier ownership contract gets its own useful example; compile-fail guidance is optional but valuable |

An API may have a secondary pattern. Record one primary label in coverage notes,
for example `P3 overload=O3; ownership=O5`. The primary label identifies the
canonical call-form presentation.

## Core assignments

These assignments are starting points for the comprehensive revamp. A writer may
change one with source evidence and a short review note.

| API/family | Pattern | Consolidation decision |
| --- | --- | --- |
| `transpose`, `expand_dims`, `flip`, `squeeze` | `O0` | No overload section unless the source exposes a real semantic form |
| `trace`, `repeat`, `roll`, `tile` | `O2` | Merge the existing table/list duplication into semantic forms; retain order/output-shape examples |
| `asarray` | `O3`, secondary `O5` | Keep exact signatures grouped by owned/view/mutable result; retain representative ownership examples |
| `array_index`, `array_index_assign` | `O4` | Canonical outer containers in Call forms; indexer kinds in Parameters; preserve mask/broadcast/placement/order examples |
| `reshape` / `into_shape` and related ownership forms | `O5` | Keep separate full-tier pages where ownership differs; preserve cloning and compile-error teaching |
| `eigh` / `eigvalsh`, `svd` / `svdvals` | `O2`, secondary `O5` | Enumerate semantic forms once; delegate builder/result detail; examples demonstrate common, order, and generalized/full-thin behavior when useful |

## Migration procedure

1. Inventory the existing `# Overloads Table`, `# Overload List`, Parameters,
   examples, and doc_draft forms. Assign `O0`-`O5` before editing.
2. Choose exactly one canonical presentation. Move accepted types, defaults,
   result differences, and restrictions into it without dropping a form.
3. Remove repeated enumerations from Parameters and the other overload section.
   Keep parameter-local ownership and shape rules in Parameters.
4. Retain examples that teach distinct behavior. Remove snippets whose only
   purpose is to repeat syntax already clear from the canonical forms.
5. Keep every changed example doc_draft-first. Existing doc_draft tests may keep
   broader executable coverage than the visible example set.
6. Record the selected pattern and batch in the applicable `doc_coverage.csv`
   notes when the family/module is reworked.

## Review test

A rework passes only when a reviewer can answer all of the following:

- Is every accepted semantic form still discoverable exactly once?
- Are ownership, shape, default, and result differences stated in their owning
  sections?
- Does each remaining visible example teach something not obvious from the
  canonical forms?
- Do doc_draft/doctests still exercise the accepted forms and real output?
- Is the result shorter because duplication left, not because a contract was
  omitted?
