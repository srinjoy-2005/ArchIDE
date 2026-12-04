# ArchiDE - Documentation Index

Welcome to the ArchiDE documentation.

## 🏗 Architecture & Specifications
*   **[Architecture Overview](architecture.md)**: Unified high-level overview of the Next.js frontend, Python FastAPI backend architecture, state rules, and compiler flow.
*   **[Decompilation & Agentic IR](decompilation.md)**: PyTorch AST decompiler, IR JSON schemas, and bidirectional roundtrip pipelines.
*   **[API & Registry Contracts](contracts.md)**: Stable boundaries, PyTorch block definitions, and JSON schema expectations.
*   **[Backend Testing](backend/testing.md)**: Specifications for automated backend unit and integration test suites.
*   **[Testing Strategy Plan](testing_plan.md)**: Roadmap for backend and frontend testing.

## 📖 Architecture Decision Records (ADRs)
*   **[ADR 001: VFS & Headless Compilation](decisions/001-vfs-and-headless-compile.md)**
*   **[ADR 002: Variable Bindings](decisions/002-variable-bindings.md)**

## 🚀 Roadmaps & Future
*   **[December Delivery Plan](release/README.md)**: December 20 feature deadline, December 31 cloud release, team schedule, authentication/storage architecture, and proposed GitHub reminders (Ref #29).
*   **[Roadmap](ROADMAP.md)**: Short-term and long-term goals (Shape Inference, Model Export, Advanced Blocks).

## 📝 Historical Changelog
*(See `docs/changelog/` for the day-to-day session wrap-ups)*
*   **[December 05, 2026](changelog/2026_12_05.md)**: Custom workspace loader, `archide.toml` `[[links]]` protection/sync model, safe scoped storage, logical Explorer hierarchy, and documentation overhaul (Ref #23).
*   **[November 18, 2026](changelog/2026_11_18.md)**: Delivery proposal, team schedule, GCP auth/storage architecture, and GitHub-only reminder design (Ref #29).
*   **[October 23, 2026](changelog/2026_10_23.md)**: Webapp PyTorch AST Decompiler Integration, bi-directional code-to-graph sync, interactive code editor, and fix for dangling graph branches (Fixes #28).
*   **[September 20, 2026](changelog/2026_09_20.md)**: Dynamic Shape Extractor, new core blocks (GELU, SiLU, LayerNorm, Embedding), scalar binary ops, multi-class AST decompiler, and canonical real-world benchmark suite.
*   **[September 18, 2026](changelog/2026_09_18.md)**: PyTorch AST decompiler enhancements, multi-input submodule handles, dynamic port synthesis, and full bidirectional roundtrip fidelity.
*   **[September 14, 2026](changelog/2026_09_14.md)**: Canvas UX: stepped wire edges, configurable port orientation & flipping, clarified variable badges, and tool shortcuts.
*   **[September 13, 2026](changelog/2026_09_13.md)**: Variable binding fixes, frontend type mismatch validation, and permissive tensor rank guards.
*   **[September 11, 2026](changelog/2026_09_11.md)**: True 1:1 VFS state mirroring, redundancy pruning, exact file paths, and decoupled Save/Load State actions.

