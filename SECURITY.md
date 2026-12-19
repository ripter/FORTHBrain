# Security Policy

## Project Security Status (`v0.1.0-alpha.2`)

FORTHBrain is **pre-release research and developer-preview software**.

- **No security audit has been completed.**
- **No hostile-input audit has been completed.** GGUF parsing (`src/gguf.fs`), Forth native code loading, and the standalone HTTP/1.1 server (`server.fs`, `tools/server/`) have **not** been hardened against untrusted model files or untrusted network clients.
- **Loopback-only HTTP server:** `server.fs` binds `127.0.0.1` by default with **no authentication, no TLS, and no rate limiting**. Do **not** bind it to public interfaces or expose it to untrusted networks, and only load GGUF files from trusted sources whose SHA-256 digests you have verified.

---

## Supported Versions

Only the current development tip and the `v0.1.0-alpha.1`/`v0.1.0-alpha.2` developer-preview lines are tracked; no long-term security support or CVE backporting is provided during alpha.

---

## Reporting a Vulnerability

- **Do NOT** report security vulnerabilities, exploitable crashes, secrets, or sensitive host details in public GitHub Issues, Discussions, or Pull Requests.
- **Private vulnerability reporting (GitHub Security Advisories):** Once the public GitHub repository (`https://github.com/ripter/FORTHBrain`) is published and Private Vulnerability Reporting is enabled by the owner under **Settings -> Advanced Security**, submit reports privately via the repository's **Security -> Advisories -> Report a vulnerability** form (`https://github.com/ripter/FORTHBrain/security/advisories/new`).
- **Owner prerequisite:** Before accepting external vulnerability reports, the project owner must enable **Private vulnerability reporting** in GitHub repository settings (and ensure security alert notifications are active). No separate email mailbox (`security@forthbrain.org` or personal email) is currently active for vulnerability intake.
