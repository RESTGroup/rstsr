# Vendored npm compatibility shims

Local packages forced through `package.json` overrides while upstream has no
released fix:

- `domutils-compat` (installed as `domutils` 4.1.2) re-exports
  `domutils@4.1.2` and restores the v3 helpers removed in v4
  (`isTag`, `isText`, `isComment`, `isCDATA`, `isDocument`, `hasChildren`,
  `findOneChild`). `css-select@5` and `cheerio-select@2.1.0` still call them.
  Remove the shim once the cheerio stack supports `domutils@4`.
- `html-minifier-terser-compat` (installed as `html-minifier-terser` 8.0.1)
  delegates `minify()` to the maintained `html-minifier@5.8.7`, which has the
  fixes for the open `html-minifier-terser` advisories, and maps the legacy
  option names used by Docusaurus. Remove the shim once
  `html-minifier-terser` publishes a patched release.

The shims' runtime dependencies (`domhandler`, `domutils-upstream`,
`html-minifier`) are direct dependencies of the book because npm does not
install dependencies of directory-linked `file:` packages.
