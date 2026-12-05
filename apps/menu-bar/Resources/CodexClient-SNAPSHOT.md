# Codex client distribution snapshot

`CodexClient/` contains the eight public source and license files pinned in
`CodexClient.lock.json`. The client code belongs to the separate
[stark-agent-clients repository](https://github.com/jshahbazi/stark-agent-clients).

Commit changes and tests in the owning repository. Copy each allowlisted file
byte-for-byte from that Git revision, verify it against `git show REVISION:PATH`
and update the lock revision and all SHA-256 values together. Keep the upstream
license intact. The builder verifies and stages the snapshot from the Stark
checkout. Clean builds can stage it offline without a sibling repository or
package installation.
