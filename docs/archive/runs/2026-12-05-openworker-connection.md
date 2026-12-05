# Stark with OpenWorker for macOS

On December 5, 2026, the macOS connection was exercised with the signed arm64 OpenWorker 0.3.1 release and a local Qwen3-4B 4-bit model. The tests used temporary profiles, loopback endpoints and dedicated test credentials.

| Component | Identity |
| --- | --- |
| OpenWorker | [v0.3.1 release](https://github.com/andrewyng/openworker/releases/tag/v0.3.1), bundle `com.openworker.desktop`, Apple signing team `4D4TN54F7T` |
| OpenWorker arm64 app archive | SHA-256 `b92d4c073399a7cb32bcf14bcd2e20a6f1cd1e5284a28019aee2d6629e20c426` |
| Model | `qwen3-4b-4bit`, source revision `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25` |
| Converted weights | Conversion manifest output SHA-256 `7c2af9a45e5b0d196f06a5cbfd6fc5cc95adf29df79885d0540f2206fb3d40d8` |

The Swift controller launched the signed application. Its sidecar acquired the expected temporary profile’s engine lock. Controller and profile tests covered reconnect, process restart, interrupted revocation, changed credentials and unrelated settings. These tests used an injected Keychain store and control channel.

With the real Stark control channel and the packaged OpenWorker sidecar, the dedicated grant allowed model discovery and Chat Completions. A function call and a follow-up containing its result completed. The ordinary OpenWorker composer also completed a text turn. The [local API tests](../../../tools/converter/tests/test_local_api_clients.py) cover independent grant revocation, and the [desktop API tests](../../../tools/converter/tests/test_desktop_api_clients.py) cover the output budget OpenWorker sends.

The ad-hoc preview from clean Stark revision `2170c3a5055694435e7768725b0ad14fecd59e7b` used generation worker SHA-256 `e91658fbc46ed27910b1f1278590aafb9e47360379f8fe02e0ae5939c92a66e5`. OpenWorker’s normal composer called `read_file` once on the intended workspace file. The tool result and the assistant’s answer contained the file’s marker. The file was unchanged. The answer included extra formatting when asked to return the exact contents. After revocation, model discovery returned HTTP 401 for OpenWorker and HTTP 200 for the control credential.

For a separate desktop check, the signed OpenWorker 0.3.1 app was installed in `/Applications`. From the same Stark preview, **Connect** and **Open OpenWorker** opened the installed app with the running `qwen4-35b-a3b-oq4e-mtp` model selected. Setup continued without account sign-in. The user tried the connection and confirmed it worked.

The preview later showed OpenWork as **Not connected**. Choosing **Connect** on its row restored the entry in the menu bar’s **Reconnect** dropdown. The menu showed OpenWork, OpenCode, OpenWorker and Pi together. With the model stopped, OpenWorker and Pi appeared dimmed.
