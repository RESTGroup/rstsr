# Book for RSTSR project

This is the user document for [RSTSR](https://github.com/RESTGroup/rstsr) project, a rust tensor toolkit.

The book lives in the `book/` directory of the `rstsr` repository and is published at <https://restgroup.github.io/rstsr/>. It is a separate Cargo workspace from the root `rstsr` workspace: the listings compile against released `rstsr` crates.

The current user document corresponds to RSTSR v0.11.0-alpha.1 (pre-release).

This book is also in early development. Frequent changes will occur.

This document uses [docusaurus](https://github.com/facebook/docusaurus) toolchain.
- To compile this book for develop, use `npm start` for English, and `npm start -- --locale zh-hans` for simplified Chinese.
- To generate full site locally, use `npm run build`.
- To test the embedded listings against released crates, use `cargo test` in this directory.

# Usage of other project sources

This project uses some js code and svg resources from [The Rust Programming Language](https://github.com/rust-lang/book).

Documents in this book are produced with AI assistance, including translation between the English and simplified Chinese versions. Per-page provenance is not tracked, and no page should be assumed to have been human-reviewed.
