# superrl development

- Product scope: a penetration-testing agent and experiment runtime for agentic RL.
- The application Agent must learn task strategy through model training. Do not add runtime Skills registries, procedural knowledge retrieval, playbook injection, or equivalent prompt knowledge systems. Keep system prompts focused on roles, tool contracts, scope and completion.
- Preserve the shared `runtime/service.py` entry for standalone and benchmark execution.
- Keep private benchmark ground truth outside Agent-visible prompts, mounts and tools.
- Sandbox network configuration is instance-owned and must propagate to each worker execution. Avoid class-level runtime monkeypatching.
- AutoPenBench execution is serial until fixed upstream container names and IPs are isolated.
- Keep training algorithms configurable. Do not assume GRPO/PPO or flatten multiple Agent histories into one conversation.
- Record task success separately from infrastructure failure. Preserve evidence on errors and attempt cleanup.
- Verify changes with `python -m pytest -q` and `python -m ruff check src tests`. Real Docker/LLM tests are separate from offline regression tests.

- Use superrl consistently for packages, runtime identifiers, client classes, image references and metadata. Historical source paths belong only in the provenance record.
- Deployment belongs to the training environment. Do not add Dockerfiles, Compose deployments, image archives, machine-specific paths, credentials or local deployment state. Keep runtime adapters configurable; image preparation is disabled by default.
