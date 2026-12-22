# Vendored: pipecat-ai/audience runtime

- Source: https://huggingface.co/pipecat-ai/audience, files under `runtime/`
- Revision: 979a299867fffd08093bcfb52ab821f5688c48cd (release rc2.1)
- License: Apache-2.0 (Copyright the Pipecat / Daily authors). See THIRD_PARTY.md.
- Integrity: every file matched the sha256 in the release's MANIFEST.json when copied (2026-10-29).
- Modifications: import paths only (`contracts.` → `cumulus.vendor.audience.contracts.`,
  `harness.` → `cumulus.vendor.audience.harness.`). Nothing else changed.
- Kept as close to upstream as possible: excluded from our lint and strict typing.
  Our own code talks to it only through `cumulus.gate.addressee`.
