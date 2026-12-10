# Security

## Reporting

Report vulnerabilities privately through [GitHub security advisories](https://github.com/skipauthenticate/atlas/security/advisories/new). Please don't open a public issue. You'll get a reply within a week.

## How Atlas is meant to run

- Atlas listens on `127.0.0.1` by default and has no login. Anyone who can reach its port can use your microphone session, read your conversations and spend your model server's time. To use it from another machine, forward the port over SSH (`ssh -L 8787:127.0.0.1:8787 host`) rather than setting `ATLAS_HOST=0.0.0.0`.
- The live socket refuses pages from other origins, so a website you visit can't drive Atlas in the background.
- Browsers allow the microphone only on `localhost` or HTTPS.
- Keys for the model server and search provider stay on the Atlas host. The page never sees them.
- Conversations are stored unencrypted in `data/atlas.db`. Microphone audio is not stored.
- Tools that reach the internet: weather (Open-Meteo, sends the place name) and web search when you configure it (sends the query). Nothing else leaves the machines you configure.
- The calculator evaluates arithmetic only, through a parsed expression tree; it never runs `eval`.
