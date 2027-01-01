# Security Policy

CitrusMaxima runs local model inference behind dependency-free HTTP servers.
Please treat exposed network endpoints as sensitive: model prompts, generated
outputs, telemetry and local-file image inputs can contain private data.

## Supported versions

Security fixes are provided on the latest `main` branch and the most recent
v1.0.x release line. Older snapshots and development branches are provided
as-is.

## Security model and safe defaults

### Network binding

- **Both servers bind loopback `127.0.0.1` by default** — Qwen4 on port `8088`,
  Mistral 5 Nano on port `8080`.
- Only change `--host`/`CITRUS_HOST`/`M5_HOST` when you intend to accept remote
  connections, and place an authenticating reverse proxy (TLS + authentication
  + origin policy) in front of any non-loopback deployment.

### Qwen4 server (`citrus_server`)

- Qwen4 has **no built-in authentication**. Starting
  `scripts/start_citrus_server.sh --host 0.0.0.0` exposes an unauthenticated
  OpenAI-compatible endpoint to the network; the launcher prints a warning, but
  does not enforce a key.
- Do not expose Qwen4 directly to untrusted networks or the public internet.
  Use loopback or a trusted LAN with a reverse proxy that enforces
  authentication and rate limits.

### Mistral 5 Nano server (`citrus_m5_server`)

- Set `M5_API_KEY=<secret>` (or pass `--api-key <secret>` directly) to require
  `Authorization: Bearer <secret>` on `/v1/*` routes.
- `scripts/start_m5_server.sh` **refuses a non-loopback `--host` unless
  `M5_API_KEY` is set**. The binary itself prints a warning if started
  directly on a non-loopback address without `--api-key`; always set a key in
  that case.
- `/health`, `/stats` and `/v1/stats` remain unauthenticated by design so local
  monitoring and the Terminal Cockpit Dashboard can poll them. Do not expose
  them to untrusted clients without a proxy.
- Use a long, random key and avoid reusing credentials from other services.

### Vision and local files

- `image_url` accepts server-side local paths, `file://` URIs, data URIs and
  raw base64. Remote `http(s)` image URLs are rejected, but local paths are
  read by the server process. Never expose local-path image input to
  untrusted clients; prefer base64 data URIs and run with least privilege.
- Logs under `logs/` and the `/stats` telemetry document may contain prompts,
  paths and request metadata. Protect them with appropriate filesystem
  permissions.

## Reporting a vulnerability

Please do **not** open a public GitHub issue for a security problem.

1. Use GitHub's **private vulnerability reporting** for this repository
   (Security tab → “Report a vulnerability” → new draft security advisory).
   Include:
   - affected component and version/commit,
   - a concise description of the vulnerability and its impact,
   - reproduction steps or a minimal proof of concept,
   - any suggested mitigation.
2. If private advisories are not enabled on the repository, contact the
   maintainer privately through the contact method listed on their GitHub
   profile and request a secure reporting channel.
3. Redact real API keys, prompts, personal data and private filesystem paths
   from reports and logs.

We will acknowledge valid reports on a best-effort basis (typically within
3 business days), assess severity, and coordinate disclosure after a fix is
available. Please allow reasonable time for a patch before publishing details.
