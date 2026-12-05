# Codex Responses adapter pilot

The manual loopback adapter streamed a full tool round trip from Codex to the
installed Stark app on 2026-12-04. The production Stark Chat Completions endpoint
served both inference requests in each run.

## Build and artifact

| Component | Tested identity |
| --- | --- |
| Adapter source | [stark-agent-clients 04604ed](https://github.com/jshahbazi/stark-agent-clients/commit/04604ed3cfdcf253b01ebbab0b376dcd3757fd09) |
| Installed Stark | 0.26.1, build 20261204235644998098 |
| Installed generation worker SHA-256 | 9d0013005026716d0f2513fdf532e18bde94d80a8f29695cdfea483f5af3345f |
| Live model | qwen4-35b-a3b-oq4e-mtp, oQ4e MLX affine 4/6/8-bit, API context 1,048,576 tokens |
| Native source metadata SHA-256 | 3909ea3961a596671491bf3df6eb7f9181a19f5a92264d05dd4838a2f6d57422 |
| Clients | Codex CLI 0.169.0 and the macOS app's bundled Codex app server 0.173.0-alpha.4.1 |

## Results

- The locked client-integration suite passed 87 checks. Coverage included
  request translation, namespaced function identity, terminal stream
  validation, disconnect cancellation, model metadata changes and credential
  separation. The suite also ran the existing Pi checks.
- Both installed Codex binaries fetched an authenticated model catalog with
  environment and command-backed credentials in isolated, synthetic checks.
  The desktop-bundled app server exposed the exact Stark ID through model/list.
- Both live clients completed one read-only shell call in a disposable
  workspace. Codex replayed the paired call and result on the second Responses
  request and the model returned the expected fixture value. Each live turn
  completed normally using the loaded Stark model.

The live checks used isolated Codex homes and a disposable adapter credential.
The initial CLI request exposed client metadata and a namespace containing
ordinary function definitions. The adapter validates and discards the client
metadata before forwarding inference and preserves the namespace and call
identity across translation.
The native desktop picker interaction, managed Stark Connections setup, broad
model qualification and performance measurement remain open.

## Follow-up check

The adapter launcher served the running Stark model with command-backed Codex
authentication in disposable client homes. The CLI selected Stark through the
documented profile and completed a file edit and read-back in a disposable
workspace. The desktop-bundled app server discovered the model and completed the
same edit and read-back, then read the file again in a second turn in the same
chat. Each reply matched its fixture. The native desktop picker remains
unverified because Computer Use could not access the app.

The launcher initially treated a temporary Stark discovery HTTP 429 as a model
configuration failure. It now passes through a retryable busy response, and a
launcher regression test verifies recovery after readiness without a restart.
The full integration suite passed 88 checks.
[Adapter fix](https://github.com/jshahbazi/stark-agent-clients/commit/c1cc2b338e39b4b1cf2c32c215b35551a347cd13)
