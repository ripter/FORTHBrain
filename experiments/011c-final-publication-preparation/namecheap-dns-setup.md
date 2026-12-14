# FORTHBrain 011C — GitHub Pages Custom Domain & Namecheap DNS Setup

**Target Official URL:** `https://forthbrain.org`  
**GitHub Account:** `ripter` (default Pages hostname: `ripter.github.io`)  
**Target Repository:** `https://github.com/ripter/FORTHBrain`  
**Registrar:** Namecheap (`forthbrain.org`)

> **Important:** Do **not** purchase Namecheap web hosting, SSL certificates, PremiumDNS, or paid email services, and do **not** configure wildcard DNS records (`*`). GitHub Pages provides free HTTPS via Let's Encrypt once DNS and verification succeed.

---

## Phase A — Account-Level Custom Domain Verification (Before Pointing DNS at GitHub Pages)

Verify domain ownership on your GitHub account **first** to prevent subdomain/domain takeover before pointing apex DNS records to GitHub Pages:

1. Log into GitHub (`ripter`), open **Settings** (profile menu) -> **Pages** (under Code, planning, and automation).
2. Click **Add a domain**, enter `forthbrain.org`, and click **Add domain**.
3. GitHub generates a unique verification `TXT` record:
   - **Host / Name:** `_github-pages-challenge-ripter` *(or the exact host string shown by GitHub)*
   - **Value:** `<actual-github-generated-verification-token>` *(copy directly from GitHub's UI — never invent this value)*
4. Log into **Namecheap -> Domain List -> Manage (`forthbrain.org`) -> Advanced DNS -> Host Records**.
5. Remove any default Namecheap **URL Redirect** or **Parking Page** records for `@` or `www` if present.
6. Add the GitHub verification `TXT` record (`Type: TXT Record`, `Host: _github-pages-challenge-ripter`, `Value: <token-from-GitHub>`, `TTL: Automatic`) and save.
7. Wait for DNS propagation, then return to GitHub **Settings -> Pages** and click **Verify**. Keep this `TXT` record active permanently.

---

## Phase B — Namecheap DNS Records for GitHub Pages (`forthbrain.org` + `www`)

In Namecheap **Advanced DNS -> Host Records**, add the official GitHub Pages DNS records:

### 1. Apex Domain (`forthbrain.org`) — Four `A` Records (IPv4)
| Type | Host | Value | TTL |
|---|---|---|---|
| `A Record` | `@` | `185.199.108.153` | `Automatic` |
| `A Record` | `@` | `185.199.109.153` | `Automatic` |
| `A Record` | `@` | `185.199.110.153` | `Automatic` |
| `A Record` | `@` | `185.199.111.153` | `Automatic` |

### 2. Apex Domain (`forthbrain.org`) — Four `AAAA` Records (IPv6, Recommended)
| Type | Host | Value | TTL |
|---|---|---|---|
| `AAAA Record` | `@` | `2606:50c0:8000::153` | `Automatic` |
| `AAAA Record` | `@` | `2606:50c0:8001::153` | `Automatic` |
| `AAAA Record` | `@` | `2606:50c0:8002::153` | `Automatic` |
| `AAAA Record` | `@` | `2606:50c0:8003::153` | `Automatic` |

*(Do **not** create a `CNAME` record on `@` at Namecheap.)*

### 3. `www` Subdomain (`www.forthbrain.org`) — One `CNAME` Record
| Type | Host | Value | TTL |
|---|---|---|---|
| `CNAME Record` | `www` | `ripter.github.io` | `Automatic` |

---

## Phase C — Post-Push Repository Pages & HTTPS Configuration

These steps **cannot** complete until after you create the empty `ripter/FORTHBrain` repository and execute the publication push:

1. Open `https://github.com/ripter/FORTHBrain` -> **Settings -> Pages**.
2. Under **Build and deployment -> Source**, choose **GitHub Actions**.
3. Confirm the **Actions** workflow (`Deploy FORTHBrain Website to GitHub Pages`) ran cleanly from the pushed `release/v0.1.0-alpha.1` branch (or check **Settings -> Environments -> `github-pages`** allows `release/v0.1.0-alpha.1`).
4. Under **Custom domain**, enter `forthbrain.org` and click **Save** (GitHub validates DNS automatically; if using GitHub Actions, GitHub stores the custom domain setting without needing a committed `site/CNAME`).
5. Wait for GitHub to provision the TLS certificate (typically a few minutes after DNS checks pass), then check **Enforce HTTPS**.
6. Verify DNS and HTTPS from your terminal:
   ```sh
   dig +short A forthbrain.org
   dig +short AAAA forthbrain.org
   dig +short CNAME www.forthbrain.org
   curl -I https://forthbrain.org
   ```
