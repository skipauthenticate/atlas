---
name: Atlas
description: A voice assistant's call screen; a light shell around one dark stage where the conversation's words are set large beside an orange wireframe sphere.
colors:
  canvas: "#fafafa"
  surface: "#ffffff"
  surface-muted: "#f3f3f3"
  ink: "#171717"
  ink-2: "#5c5c5c"
  ink-3: "#6b6b6b"
  hairline: "#e4e4e4"
  hairline-strong: "#c9c9c9"
  stage: "#242321"
  stage-edge: "#302a27"
  stage-rule: "#3a3431"
  stage-raised: "#2f2c29"
  stage-text: "#fff6ef"
  stage-text-2: "#dcb6a7"
  stage-text-3: "#a8978e"
  stage-struck: "#9d928b"
  voice-orange: "#ff5b35"
  call-orange: "#b8461f"
  call-orange-hover: "#9e3a17"
  live-dot: "#f17e55"
  danger: "#a93429"
  danger-hover: "#8c2a20"
  ok: "#2f8f5b"
typography:
  display:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "clamp(2.5rem, 5.7vw, 5.125rem)"
    fontWeight: 500
    lineHeight: 1.02
    letterSpacing: "-0.05em"
  reply:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "clamp(1.75rem, 3.2vw, 3rem)"
    fontWeight: 500
    lineHeight: 1.12
    letterSpacing: "-0.025em"
  said:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "clamp(1.125rem, 1.6vw, 1.5rem)"
    fontWeight: 400
    lineHeight: 1.35
  title:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "1rem"
    fontWeight: 650
    lineHeight: 1.5
    letterSpacing: "-0.02em"
  body:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 560
    lineHeight: 1.5
  mono:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.4
  mono-small:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "0.6875rem"
    fontWeight: 400
    lineHeight: 1.4
rounded:
  control: "6px"
  panel: "8px"
  stage: "18px"
spacing:
  space-1: "4px"
  space-2: "8px"
  space-3: "12px"
  space-4: "16px"
  space-5: "20px"
  space-6: "24px"
  space-8: "32px"
components:
  button-call:
    backgroundColor: "{colors.call-orange}"
    textColor: "#ffffff"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "0 20px"
    height: "44px"
  button-call-hover:
    backgroundColor: "{colors.call-orange-hover}"
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.canvas}"
    rounded: "{rounded.control}"
    height: "38px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.control}"
    padding: "0 16px"
    height: "38px"
  button-secondary-hover:
    backgroundColor: "{colors.surface-muted}"
  button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.ink-2}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "32px"
  button-ghost-hover:
    backgroundColor: "{colors.surface-muted}"
    textColor: "{colors.ink}"
  button-danger:
    backgroundColor: "{colors.danger}"
    textColor: "#ffffff"
    rounded: "{rounded.control}"
    height: "44px"
  button-danger-hover:
    backgroundColor: "{colors.danger-hover}"
  button-stage:
    backgroundColor: "{colors.stage-raised}"
    textColor: "{colors.stage-text}"
    rounded: "{rounded.control}"
    size: "44px"
  button-stage-pressed:
    backgroundColor: "{colors.stage-text}"
    textColor: "{colors.stage}"
  stage:
    backgroundColor: "{colors.stage}"
    textColor: "{colors.stage-text}"
    rounded: "{rounded.stage}"
  stage-notice:
    backgroundColor: "{colors.stage-raised}"
    textColor: "{colors.stage-text}"
    rounded: "{rounded.panel}"
    padding: "12px 16px"
  tool-chip:
    backgroundColor: "transparent"
    textColor: "{colors.stage-text-2}"
    typography: "{typography.mono-small}"
    rounded: "{rounded.control}"
    padding: "3px 8px"
  composer:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "8px 8px 8px 16px"
  top-bar:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    padding: "0 20px"
    height: "56px"
  history-drawer:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    width: "min(320px, 90vw)"
---

# Design System: Atlas

## Overview

**Creative North Star: "The Voice Studio"**

Atlas is one screen: the call. A plain light shell (white top bar, near-white canvas, hairline borders) frames a single dark stage, and the stage is where the conversation happens. On it, the words of both sides are set large enough to read from across a room, beside an orange wireframe sphere drawn on a canvas that ripples with whichever voice is active. Everything else (history, timers, lists, latency) stays off the stage or in its corners until it matters.

The look is the original Atlas voice studio, cut down to the call. It refuses the chat-log-with-sidebars layout: no message bubbles, no permanent side panels, no log-first page. The previous warm-paper, serif-transcript design was rejected in full and is not part of this system.

The stage is dark in both themes. Only the shell changes when the user switches to dark mode.

**Key Characteristics:**
- One dark stage, framed by a neutral light shell; the stage never changes with the theme.
- Words are the interface: Atlas's reply is set at reply size, the user's words smaller and muted, earlier lines step down and fade at the top.
- Orange belongs to Atlas's voice: the sphere, the caret, tool and notice icons, and the strike on cut-off words. One deeper orange fills the Start call button.
- System sans with tight negative tracking on large type; system mono only for measurements and machine facts.
- Flat surfaces separated by hairlines; the only drop shadow is on the history drawer.

## Colors

A neutral grey shell, one warm near-black stage with warm off-white words, and orange for the voice.

### Primary
- **Voice Orange** (#ff5b35): Atlas's voice on the stage. Used for the typing caret, the line through cut-off words, tool and notice icons, and the brand mark's glyph. The sphere's strokes run a gradient from rgba(255, 196, 98) at the top ring to rgba(255, 125, 98) at the bottom, at 0.88 alpha. Never used as a fill behind text.
- **Call Orange** (#b8461f, hover #9e3a17): the fill of the Start call button only, deep enough that white text on it passes AA.
- **Live Dot** (#f17e55): the stage's state dot while a call is active (any state except off and muted).

### Neutral (shell)
- **Canvas** (#fafafa): page background.
- **Surface** (#ffffff): top bar, composer, history drawer, secondary buttons.
- **Surface Muted** (#f3f3f3): hover fill for ghost and secondary buttons and history rows; the active history row.
- **Ink** (#171717), **Ink 2** (#5c5c5c), **Ink 3** (#6b6b6b): body text, secondary text (provider status, ghost buttons), tertiary text (timestamps, placeholders).
- **Hairline** (#e4e4e4) and **Hairline Strong** (#c9c9c9): borders on the bar, composer, drawer and secondary buttons; the strong one on hover and focus-within, and for the idle status dot.
- Dark theme shell: canvas #141312, surface #1c1b1a, surface muted #232220, ink #efefed / #b9b6b2 / #9d9994, hairlines #2e2c2a / #46433f.

### Neutral (stage)
- **Stage** (#242321; #1f1e1c in the dark theme) with **Stage Edge** (#302a27; #36302c dark) as its 1px border.
- **Stage Rule** (#3a3431): the line above the control strip and the borders of notices, tool chips and stage buttons.
- **Stage Raised** (#2f2c29): fills of notices and stage buttons.
- **Stage Text** (#fff6ef): Atlas's reply and the welcome heading. **Stage Text 2** (#dcb6a7): the user's words, hints, readout labels, the model name. **Stage Text 3** (#a8978e): earlier lines, tool arguments, the off-state dot. **Stage Struck** (#9d928b): the colour of words Atlas did not get to say.

### Status
- **Danger** (#a93429, hover #8c2a20): End call button, provider-offline dot, the delete confirmation in history, and the tint of the alert banner (mixed at 7% into surface, 35% into the border).
- **OK** (#2f8f5b): the Connected status dot.

### Named Rules
**The One Orange Button Rule.** Call Orange fills exactly one control, Start call. Every other filled button is ink, danger, or stage-raised.

**The Dark Stage Rule.** The stage keeps its dark palette in both themes; only the shell tokens change with `[data-theme="dark"]`.

## Typography

**Sans:** the system UI face (ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif). Large type is set at weight 500 with negative tracking so it reads as a single shape from a distance.
**Mono:** the system monospace (ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace), used for the stage's meta row, tool chips and latency values only.

Numbers are tabular everywhere (`font-variant-numeric: tabular-nums` on body). The type scale is fixed in rem; only the stage words (display, reply, said) are fluid, because they are read from across a room.

### Hierarchy
- **Display** (500, clamp(2.5rem, 5.7vw, 5.125rem), line-height 1.02, -0.05em): "Talk to Atlas" on the empty stage only.
- **Reply** (500, clamp(1.75rem, 3.2vw, 3rem), 1.12, -0.025em, `text-wrap: pretty`): Atlas's current reply.
- **Said** (400, clamp(1.125rem, 1.6vw, 1.5rem), 1.35): the user's words, in Stage Text 2.
- **Earlier lines** (400, 1rem, 1.45, no tracking, Stage Text 3): any line that is not the newest pair steps down to this size.
- **Title** (650, 1rem, -0.02em on the brand name): the "Atlas" wordmark in the bar and the History drawer heading.
- **Timer count** (650, 1.5rem, -0.02em): the countdown in a timer notice.
- **Body** (400, 0.875rem, 1.5): default text, hints, history rows.
- **Label** (560, 0.8125rem): button text at sm and md sizes; lg buttons use 0.875rem at 650.
- **Mono** (400, 0.8125rem, 1.4): the stage meta row (state word, model name). Readout values use mono at 560, 0.875rem, 1.3.
- **Mono Small** (400, 0.6875rem, 1.4): tool chips.

### Named Rules
**The Mono Means Measured Rule.** Monospace appears only on machine facts: state, model name, tool calls, milliseconds. Words people say are never mono.

## Layout

- **Shell:** a two-row grid, a 56px top bar then the main area. The main area is a column with 12px gaps, max width 1440px, centred, 20px padding (12px under 860px).
- **Top bar:** brand mark and name, History (ghost button), a flexible spacer (shows "Reconnecting…" when disconnected), provider status, theme toggle. Provider status hides under 860px.
- **Stage:** fills the remaining height. Three rows: meta row, body, control strip. Meta and strip padding is 16px vertical and clamp(18px, 3vw, 44px) horizontal.
- **Stage body:** two columns, words and sphere, at 1.15fr : 1fr with a clamp(16px, 3vw, 48px) gap and clamp(20px, 5%, 80px) side padding. The words column is bottom-aligned; the newest line sits at the bottom and earlier lines scroll away under a top fade (mask from transparent to opaque over the first 15%). Notices sit above the sphere in the right column, and the sphere shrinks to make room rather than being covered.
- **Control strip:** call controls and the state hint on the left, three latency readouts on the right, separated from the body by a Stage Rule line.
- **Composer:** a single field under the stage.
- **Breakpoint 860px:** the body becomes one column, sphere on top at min(46vw, 200px) square, words below, notices below the words; notices compact, list contents and the hint hide, the strip wraps.
- **Spacing:** a 4px-based scale (4, 8, 12, 16, 20, 24, 32). Line gap in the conversation is 20px; the conversation has 32px top and bottom padding.

## Elevation & Depth

Flat. Surfaces are separated by tone and 1px hairlines, not shadows. The stage reads as a recessed dark panel inside the light shell because of colour alone.

**Shadow Vocabulary**
- `0 12px 36px rgb(17 17 17 / 0.12)` (dark theme `0 12px 36px rgb(0 0 0 / 0.5)`): the History drawer, the one element that floats over the page.
- Focus ring `0 0 0 2px var(--canvas), 0 0 0 4px var(--text)`: a two-ring outline drawn with box-shadow on every `:focus-visible` element; the composer shows it on the whole field when its input has focus.

The drawer's backdrop is rgb(17 17 17 / 0.32) (rgb(0 0 0 / 0.5) in dark).

## Shapes

- **Control** (6px): buttons, tool chips, history rows.
- **Panel** (8px): composer, notices, alert banner, the 28px brand mark.
- **Stage** (18px): the stage only. It is the one large rounded shape on the page.
- Dots are circles (7px) for state and provider status.
- Borders are always 1px solid.

## Components

### Buttons
Quiet rectangles; colour comes only from role. All share 6px corners, a 1px border (transparent unless stated), an 8px icon gap, and a 120ms colour transition. Sizes: sm 32px tall with 12px padding, md 38px with 16px, lg 44px with 20px and 650 weight. Icon-only buttons are square at the same heights and carry an `aria-label` that doubles as a tooltip. Disabled: 0.45 opacity, not-allowed cursor.
- **Call:** Call Orange fill, white text, lg. Start call only.
- **Primary:** ink fill, canvas text; hover drops to 0.88 opacity. Used for Send in the composer.
- **Secondary:** surface fill, hairline border; hover strong border and muted fill. Used for New conversation.
- **Ghost:** no fill, Ink 2 text; hover muted fill and ink text. Used in the top bar and drawer header.
- **Danger:** danger fill, white text. End call.
- **Stage:** stage-raised fill, stage-rule border, stage text; hover border lightens to Stage Text 3; `aria-pressed="true"` inverts to stage-text fill with stage-coloured icon (Mute).

### Stage (signature)
The dark panel described in Layout. Its meta row carries a 7px state dot (Stage Text 3 when off or muted, Live Dot otherwise, pulsing to 0.35 opacity every 1.2s while hearing or speaking), the state word, and the model name right-aligned in Stage Text 2.

### Conversation lines
A list, not bubbles. The user's line is Said style; Atlas's is Reply style; a line still arriving ends in a Voice Orange caret (0.08em wide, blinking once a second). When the user cuts Atlas off, the unheard part stays visible inside `<s>` in Stage Struck with a 2px Voice Orange line through it. The newest line enters with a 6px rise and fade over 240ms.

### Sphere (signature)
A canvas of 32 latitude rings, tilted, drawn with thin orange strokes (line width 0.32% of the smaller side). At rest it is still at 0.55 alpha; in a call it turns slowly, faster while thinking, and its ripple grows with the user's microphone level while hearing and with a synthetic envelope while speaking. With reduced motion it is drawn still.

### Notices
Timers and changed lists, in the stage corner, only while they exist. An 8px-radius stage-raised card with a stage-rule border, a Voice Orange icon, a label, and a timer count or the last five list items. They enter with the same rise-and-fade as lines. A list notice disappears 8 seconds after its change.

### Tool chips
Inline above a reply while Atlas uses a tool: mono small text in Stage Text 2, stage-rule border, 6px corners, a spinning loader while running, then a check (or a wrench on error). Arguments follow in Stage Text 3.

### Readouts
Three label-over-value pairs in the strip: Words ready, First token, First sound. Labels are 0.8125rem Stage Text 2; values are mono. An em dash stands in before any measurement. The median sits in the tooltip, not on screen.

### Composer
A surface field with a hairline border and 8px corners, a 1rem input with no border of its own, and an icon-only primary Send button. Focus-within strengthens the border; keyboard focus draws the focus ring around the whole field.

### Top bar and status
White bar with a bottom hairline. The brand mark is a 28px stage-coloured tile with a Voice Orange audio-lines glyph. Provider status is a 7px dot plus words (Checking…, Connected, Provider offline), so colour never carries the meaning alone.

### History drawer
A native `<dialog>` from the left, min(320px, 90vw) wide, surface fill, right hairline, the one drop shadow, sliding in 24px over 180ms. Rows are full-width buttons with a medium-weight title and a 0.6875rem timestamp; the delete button appears on row hover or focus and turns danger-coloured to confirm.

### Alert
A banner above the stage for provider problems: danger-tinted surface and border, 8px corners, a ghost dismiss button.

## Do's and Don'ts

### Do:
- **Do** keep the stage dark (#242321 with a #302a27 edge) in both themes.
- **Do** set Atlas's words at reply size (clamp(1.75rem, 3.2vw, 3rem), weight 500, -0.025em) and the user's at said size in #dcb6a7.
- **Do** show cut-off words struck through in #9d928b with a 2px #ff5b35 line, never delete them from view.
- **Do** keep Call Orange (#b8461f) for the Start call button alone.
- **Do** pair every status colour with a word.
- **Do** use system mono only for state, model, tool calls and milliseconds.
- **Do** separate surfaces with 1px hairlines and tone; reserve the drop shadow for the history drawer.
- **Do** respect reduced motion: the sphere is drawn still and animations collapse to 1ms.

### Don't:
- **Don't** render the conversation as message bubbles, a chat log, or with permanent sidebars.
- **Don't** put timers, lists, history or latency on the stage before they matter; they appear when they exist and leave when done.
- **Don't** use Voice Orange (#ff5b35) as a fill behind text; it fails contrast for white text.
- **Don't** bring back the rejected look: warm paper, serif transcript, contour texture, teal and vermilion.
- **Don't** add shadows to buttons, the stage, notices or the composer.
- **Don't** use a radius other than 6px, 8px, or 18px (stage only).
