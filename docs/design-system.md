# Design system

Atlas looks like a field instrument: ink on warm paper, contour lines for texture, one color for "your turn" and one for "Atlas's turn". This page lists the tokens and components and the rules for using them. Tokens live in `web/src/styles/tokens.css`; components in `web/src/ui/`.

## Rules

1. Components use token names only. A raw color, size or duration in a component file is a bug.
2. Teal (`--accent-*`) means listening and focus. Vermilion (`--voice-*`) means Atlas speaking and "cut". Don't use either for decoration.
3. Color never carries meaning alone. Every state also has a word, and every status dot sits next to text.
4. One primary button per view. Primary is ink, not color: it is the decisive action on the page.
5. Motion explains state changes and nothing else, and everything stops under `prefers-reduced-motion`.

## Color

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--gray-1` … `--gray-12` | paper `#f7f4ee` … ink `#1d1b17` | `#121110` … `#efe9de` | Surfaces (1-4), borders (5-7), text (9-12); 9 and up pass WCAG AA on the page color |
| `--accent-9` / `-11` | `#0f6b5f` / `#0d5d53` | `#3fae9c` / `#7fd3c4` | Listening, focus ring, the user's label |
| `--voice-9` / `-11` | `#e0512b` / `#a8361a` | `#f26a42` / `#ff9a78` | Speaking, Atlas's label, cut-off marks, timers |
| `--danger-9` / `-11` | `#c8371d` / `#9d2a14` | `#c8432a` / `#ff8f78` | Errors, End call |
| `--bg`, `--surface`, `--surface-raised` | | | Page, panels, inputs |
| `--text`, `--text-muted`, `--text-faint` | | | Body, secondary, labels and placeholders |

`--text-faint` is for labels and hints only; it is not for sentences someone must read.

## Type

| Token | Family | Use |
| --- | --- | --- |
| `--font-serif` | Newsreader (variable, optical sizes) | What Atlas says, titles, the state word |
| `--font-sans` | Instrument Sans (variable) | Interface text and what the user says |
| `--font-mono` | IBM Plex Mono | Labels (`.legend`), readings, tool calls, keys |

Sizes: `--text-xs` 11.5 px, `--text-sm` 13, `--text-md` 15 (body), `--text-lg` 17, `--text-xl` 22, `--text-speech` 21 (Atlas's words), `--text-display` 44. The `.legend` class sets small mono capitals with `--tracking-label`, like the legend on a map.

Fonts are bundled from npm (`@fontsource`), so the page never asks a font service for anything.

## Space, shape, depth, motion

- Space: a 4 px grid, `--space-1` (4) to `--space-12` (48).
- Radius: `--radius-sm` 4, `--radius-md` 8, `--radius-lg` 14, `--radius-full` for pills.
- Shadow: `--shadow-1` for resting controls, `--shadow-2` for overlays. Most separation comes from hairline borders, not shadows.
- Motion: `--duration-fast` 120 ms for hover and press, `--duration-base` 220 ms for state, `--duration-slow` 420 ms for content arriving; easing `--ease-out`.
- Texture: `--contour`, an SVG of contour lines, shown at `--contour-opacity` behind empty space only.

## Components

| Component | File | Notes |
| --- | --- | --- |
| `Button` | `ui/Button.tsx` | `variant`: primary (ink), secondary, ghost, danger. `size`: sm 28, md 36, lg 48 (pill). Icon-only buttons take `label`, which becomes the accessible name and tooltip. |
| `Switch` | `ui/Switch.tsx` | A real checkbox with `role="switch"` and a visible label. |
| `Kbd` | `ui/Kbd.tsx` | A key cap for shortcut hints. |
| `Status` | `ui/Kbd.tsx` | A dot plus words: ok, warn, error, idle. |
| `.legend` | `styles/base.css` | Mono capitals for labels and readings. |

Feature components (`web/src/features/`) compose these: `Orb` (the call state), `Transcript`, `Dock` (call controls and composer), `Sidebar` (history and provider status) and `Panel` (timers, lists, latency).

## The orb

The orb draws six contour rings on a canvas, redrawn every frame:

- **listening / waiting:** rings breathe; waiting adds three beats at the summit
- **hearing:** the terrain rises with the microphone level
- **thinking / starting:** dashed rings turn
- **speaking:** rings travel outward in vermilion
- **off / muted:** gray and still

It reads its colors from the tokens, so it follows the theme. It is hidden from assistive technology; the status line next to it says the same thing in words.

## Adding a component

1. Put it in `web/src/ui/` if it has no knowledge of Atlas; otherwise in `features/`.
2. Write its styles in a CSS module next to it, using tokens only.
3. Give every interactive element a visible focus state (the global `:focus-visible` ring does this for buttons and inputs) and an accessible name.
4. Check it in both themes and at 600 px width.
