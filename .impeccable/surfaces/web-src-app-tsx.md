---
version: 1
slug: "web-src-app-tsx"
primary_target: "web/src/App.tsx"
related_targets: []
---

Scope: the whole Atlas web app (one screen: the call), web/src. Mode: Operate.
Audience and job: see PRODUCT.md. The screen centres on the words; secondary things appear when relevant; success = feels fast, calm when idle, zero learning.

## Direction contract

THESIS: The original Atlas voice studio, cut down to the call. A dark stage holds the conversation's words at reading-from-the-room size beside the orange wireframe sphere; everything else (history, timers, lists, latency detail) stays off screen until it matters. Refuses the chat-log-with-sidebars layout and the previous paper-and-serif look.
OWN-WORLD: Original Atlas tokens: neutral #fafafa canvas, white surfaces, #171717 ink, #e4e4e4 hairlines, 6-8 px radii; the stage #242321 with #302a27 edge, warm white #fff6ef words and #dcb6a7 secondary; orange #ff5b35 sphere strokes and a burnt-orange Start call pill; system sans, tight negative tracking on display, small system mono for measurements only.
STORY: The visitor sees "Talk to Atlas" and one orange Start call button; presses it; talks; sees their words appear and Atlas's reply set large, struck through where they cut in; a timer appears in the stage corner while it runs; they can type below, or open History from the top bar.
FIRST VIEWPORT: 56 px white top bar (mark + Atlas, History, provider status, theme). Below, the stage fills the viewport with 20 px gutters: mono meta row (state dot + word left, model right); body split words-left (about 55%) and sphere-right; bottom strip with call controls left and three latency readouts right. Composer field under the stage.
FORM: seed: none (pinned) "keep it closer to what was there originally" (user, 2026-12-10, after one roll and one re-roll; original = skipauthenticate/atlas main, docs/assets/voice-studio.png).
FINISH: "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
