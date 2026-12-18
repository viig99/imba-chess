[package]
name = "imba_chess"
edition = "v0.13.3"
version = "0.1.0"

[dependencies]
ael = { path = ".gen/ael" }
packs = { path = ".gen/packs" }

[ael]
# Repository-relative globs excluded from source indexing.
# Local pre-Square retrofit research helpers are outside the portable system spec.
ignore = ["src/imba_chess/transfer/**"]
