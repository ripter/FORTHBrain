# Security Policy

## Project Security Status (`v0.1.0-alpha.1` Proposed)

FORTHBrain is **pre-release research and developer-preview software**.

- **No security audit has been completed.**
- **No hostile-input audit has been completed.** GGUF parsing (`src/gguf.fs`), Forth native code loading, and the standalone HTTP/1.1 server (`server.fs`, `tools/server/`) have **not** been hardened against untrusted model files or untrusted network clients.
- **Loopback-only HTTP server:** `server.fs` binds `127.0.0.1` by default with **no authentication, no TLS, and no rate limiting**. Do **not** bind it to public interfaces or expose it to untrusted networks, and only load GGUF files from trusted sources whose SHA-256 digests you have verified.

---

## Supported Versions

Only the current development tip (`main`) and the proposed `v0.1.0-alpha.1` developer preview are tracked; no long-term security support or CVE backporting is provided during alpha.

---

## Reporting a Vulnerability

> **Open release decision:** An owner-approved dedicated public security-reporting email address has **not** yet been designated prior to initial public repository launch (tracked in [`experiments/011b-public-presentation/owner-decisions.md`](experiments/011b-public-presentation/owner-decisions.md)).

Until a dedicated security contact or private advisory channel is configured on the public repository host:

- **Do not** post exploitable vulnerabilities, secrets, or sensitive host details in public issues.
- **Do not** send private credentials or personal data in pull requests.
- Once the public repository host is finalized by the owner, private security advisories (e.g., GitHub Private Vulnerability Reporting) or the designated security contact will be added here.
