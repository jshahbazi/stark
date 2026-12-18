# Stark menu bar UI/UX redesign proposal

Status: revised proposal for review. Scope: the macOS menu bar app and the windows it opens. Date: 2026-12-13.

Companion artifacts: `mockup.html`, a self-contained interactive prototype (open in a browser; no build step, no network access), and `compare.html`, which shows the Beginner and Advanced tabs of Models and Connections side by side.

## 1. Direction

Stark is a local inference engine that people reach from the menu bar and then wire into their own harness. This redesign keeps that shape:

- **The dropdown is the product home.** Everything starts and ends there.
- **Users bring their own harness.** OpenWork, OpenCode Desktop, Pi or any OpenAI-compatible client owns the agent loop, tools and history. Stark serves the model and the local API.
- **The Playground is a test bench, not a chat product.** One prompt, one output, a few controls, no threads, no history, no system-prompt editor.
- **Beginner and Advanced are tabs inside Models and Connections.** The dropdown is the same for everyone. The tabs exist only where the choice between a plain recommendation and full technical detail actually matters.
- **The cat logo stays.** The existing assets (`Resources/Stark.jpg`, `Resources/MenuBarTemplate.png`) are used unchanged. No redrawing, recolouring or replacing the mark.

## 2. Audit of the current experience

| Surface | What it does today | What gets in the way |
| --- | --- | --- |
| Menu bar popover | Status dot, GPU memory percentage and bar, running model, Start/Stop, Guided setup or Manage Models, update actions | Metrics lead; connections and the next useful action are not the centre |
| Guided Setup | Beginner flow: task, speed/quality, recommendation, download, connect an app | A long prerequisite chain before the first reply; the beginner experience applied globally instead of where the choice happens |
| Manage Models | Four tabs (Installed, Top Models, Model Catalog, Add from Source), universal search, sorting, filters, folding rules | The most complex surface; policy is exposed as navigation |
| Playground | Chat and Decision modes, attachments, Advanced Options, metrics | It behaves like a chat harness: conversation state, system prompt, generation settings. Replies do not stream |
| Connections | App-specific flows for OpenWork, OpenCode Desktop and Pi, plus a custom OpenAI-style connection | The actual purpose, "connect my harness", is buried under per-app setup prose |
| Advanced Options | System prompt, context, output limit, thinking, MTP, thinking budget | Chat settings and app settings live in different mental models |
| Updates | Background check, download, verified install | Correct, but only visible in the menu |

Recurring problems:

1. **Window sprawl.** Setup, models, playground, connections and settings are independent windows reached from a popover, with no stable sense of "where am I".
2. **Mode split.** Beginner and Advanced were two different UIs. The redesign keeps them as tabs only inside Models and Connections, where beginners and experts actually make different choices.
3. **Metrics before meaning.** Memory percentages, slot tables and throughput appear before the task.
4. **A heavy Playground.** Conversation state and advanced options turn a test bench into a shadow harness.
5. **Catalog complexity.** Tabs, filters, folding, hide-unsupported and pagination are policy exposed as navigation.
6. **Connections are not the hero.** The one thing users actually need, connecting their harness, is the most prose-heavy area.
7. **Caveat density.** Long paragraphs carry information that should be structure, badges or inline help.
8. **Visual identity.** The website has a warm paper, charcoal and gold language; the app is mostly default SwiftUI.

## 3. Principles

1. **The dropdown is home.** Every task starts there, and the menu bar icon is always the way back.
2. **Serve the harness.** Stark is a model server and a connection surface. Do not rebuild the agent loop.
3. **Playground, not product.** The test bench stays small: one prompt in, one result out, clear and disposable.
4. **Progressive disclosure instead of a global mode.** Beginner and Advanced are tabs inside Models and Connections, not a persona switch over the whole app; the dropdown stays the same for everyone. Advanced settings still live behind "More options" and in Settings.
5. **Calm status, loud actions.** State is a quiet sentence plus a dot. The next action is always obvious.
6. **Explain in place.** Plain language first; technical detail on demand.
7. **Native first.** Standard macOS windows, keyboard access, VoiceOver, focus rings and Reduce Motion.
8. **Keep the identity.** The existing cat mark, warm paper, charcoal and gold.

## 4. Information architecture

```
Menu bar icon
└─ Dropdown (home)
   ├─ Running model card (name, quantization, memory, Start/Stop)
   ├─ Manage models
   ├─ Connect a harness
   ├─ Open Playground
   ├─ Connected harness rows (set-up harnesses only)
   └─ Footer: Settings, Updates, Appearance, Quit

Windows opened from the dropdown
├─ Playground   (single-prompt test bench: Chat or Decide)
├─ Models       (installed and available models; Beginner or Advanced tab)
├─ Connections  (harnesses and local API details; Beginner or Advanced tab)
└─ Settings     (appearance, generation defaults, storage, privacy, advanced)
```

There is no main window with a sidebar, no global Beginner/Advanced switch, no thread list and no chat history. Recent conversations are the harness's job.

## 5. Surface specifications

### 5.1 Dropdown

Width about 360 points. Top-right, anchored to the menu bar icon.

```
[logo] Stark                       [Running]
Qwen3.8-27B           4-bit · 15.2 GB
Memory  58 / 96 GB  [================----]
[ Stop model ]                          Change…

[ Manage models                               ⌘M ]

[ Open Playground ]   [ Connect a harness ]

Harnesses                          Manage
  OpenWork            Connected
  OpenCode Desktop    Connected

[Settings] [Updates] [Appearance]              Quit
```

- **Header:** the unchanged logo asset, the product name and a status chip (`Running`, `Loading`, `Idle`, `Error`).
- **Model card:** readable name, quantization, size, a memory line that says bytes as well as a percentage in the tooltip, a small one-line metrics row under it (input and output rates and elapsed time against the estimate, such as "840 tok/s in · 42 tok/s out · 1.2 s of 12 s"; "Stopped" when idle) in the same size as the memory text, a Start/Stop control for the loaded model, and a Change action. Clicking the card opens Models.
- **Primary action:** Manage models. It is the only filled button.
- **Secondary actions:** Open Playground and Connect a harness.
- **Harness rows:** only harnesses that are already set up appear, each with a coloured dot plus a word, never colour alone. Unset harnesses live in Connections so the menu stays short. Clicking a row opens Connections with that harness selected. With none connected, the section is hidden and Connect a harness is the only path.
- **Footer:** icon buttons with tooltips for Settings, Check for updates and Appearance, plus Quit.
- **Start/Stop is always present.** It is the model lifecycle control: Stop while running, Start while idle. The status chip and card reflect the same state, and starting or stopping never opens a window.
- **Not in the dropdown:** slot tables, throughput metrics, GPU percentages, catalog browsing, chat history and generation options.
- **States:** no model installed (one "Find a model" action), loading (progress plus Stop), running (normal), stopped (Idle plus Start), error (message plus Retry). Each state has exactly one obvious next action.

The dropdown dismisses on outside click and Escape, and every window action also closes it.

### 5.2 Playground

A small window, about 660 by 540. Title "Playground"; subtitle "Test a model. This is not a harness."

- **Header controls:** a model picker (running and installed models), a Chat/Decide segmented control, and Clear.
- **Chat:**
  - One prompt field, one optional image attachment when the model supports vision, and Run/Stop.
  - The output streams into a plain output area with a copy action.
  - One line of metrics after the run: first-token time, output tokens/s, prompt tokens and elapsed time. No tables.
  - No conversation history: each Run replaces the output. Clear empties it.
- **Decide:** question, 2 to 16 choice chips and one optional image. The result is a ranked bar list with the top choice emphasised and a short note that it is a comparative readout, not calibrated confidence.
- **Footer:** "For real work, connect your harness" with a button to Connections.
- **Deliberately absent:** threads, system prompt, context size, output limit, thinking mode, MTP toggle. Those live in Settings as defaults or in the harness's own request.
- **States:** model loading, streaming with Stop, stopped, output limit, context limit, error. Each is a short inline message with one action.

### 5.3 Models

A compact manager window, about 780 by 580.

- **Beginner (default).** Recommendations come first: Best first model, Best quality and Long documents, each with a one-line reason and a Use this model action. Rows show the name, size and whether the model reads images. The inspector shows a plain description, memory needed, image support and one primary action. Add-from-source, filters beyond All and Installed, and removal are hidden.
- **Advanced.** Search covers installed and available models in one field; filters are chips (All, Installed, Text, Vision, Decision, Tools). Rows show the readable name, capability badges, quantization, size and state (Running, Installed, Available). The detail pane shows the description, source link, exact size, context, supported modes and actions Run, Stop and Remove. Removal names the model and asks once. Add model is an inline form at the top of the list: source, Text or Text + Image, Check compatibility, then Install with progress.
- **One tab per window.** Beginner is the default, Advanced is one click away, and each window keeps its own choice. Switching to Beginner resets hidden filters and selection so nothing invisible stays active.
- Recommended and ranked models are filters in Advanced, not separate tabs. Catalog browsing is the same list with an Available state.
- The dropdown only ever shows the running model; all browsing happens here.

### 5.4 Connections

The most important window after the dropdown. About 700 by 560.

- **Beginner (default).** It assumes the user does not know what this screen is, and it is one pane: the harness list and the detail view are combined, with details expanding inline under the chosen app. A short guide says Stark runs the model on the Mac and the connected app is where they type. OpenWork is presented first as the recommendation for most people, with Open or Set up plus See details, while every other app stays available below under "Other apps you can use". State words are friendly (Ready, Not connected, Details ready), each app gets a plain kind label (General work app, Coding app, Terminal app, Any compatible app), and an expanded app shows a "What to do" numbered list plus the primary action (Connect or Open app). It hides the endpoint for managed apps and explains "Nothing to copy. Stark connects to OpenWork for you". A custom OpenAI-compatible app still shows its base URL, key and model ID because it needs them.
- **Advanced.** The full harness list with Connected, Not set up and API ready, plus base URL, masked API key with Copy and Rotate, model ID and Test connection.
- **One tab per window.** Beginner is the default and Advanced is one click away; the tab is a display choice, not a permission.
- Harness list: OpenWork, OpenCode Desktop, Pi, Custom app. Each row has a state chip and one action (Open, Connect, Manage, Copy details).
- App-specific setup opens a focused sheet with detected prerequisites and a single next step. Failures name the fix and offer Retry.
- The custom path is a first-class form for any OpenAI-compatible client, not an afterthought.
- A short, plain statement of the boundary: Stark serves models on 127.0.0.1; the harness owns tools, approvals and history.

### 5.5 Settings

One scrollable window, about 680 by 540, grouped into sections.

- **General:** appearance (System, Light, Dark), launch at login, show in menu bar.
- **Generation:** defaults for context, output limit, thinking and MTP. Each control has "Use model default".
- **Models:** library folder, download cache, free space, clear cache.
- **Privacy:** what is stored where, clear playground output, no telemetry. No prompt or response logging.
- **Advanced:** developer mode, Activity inspector, logs (separate window), worker versions.
- **About:** version, build channel, licenses, update check.

Advanced Options stops being part of the Playground. Generation defaults move here, and per-request overrides belong to the harness's API request.

### 5.6 Beginner and Advanced tabs

Only Models and Connections have them. They are local display choices, not a global mode.

- **Beginner is the default** and answers the common question first: which model should I use, or how do I connect my app.
- **Advanced is one click away** and exposes filters, metadata, endpoints, keys and destructive actions.
- **Each window keeps its own tab.** Connections can be Advanced while Models stays Beginner.
- **The dropdown never changes.** It always shows the running model, Start/Stop, the primary actions and connected harnesses.
- **Nothing is hidden permanently.** Switching to Beginner resets filters and selection that would otherwise be invisible, and switching back restores the full view.
- **Not a gate.** The tab never blocks a feature or asks the user to graduate; it only changes how much detail is shown.

This replaces the old global Beginner/Advanced persona split and the Guided Setup prerequisite chain.

## 6. States and copy

Short, direct, second person. No internal vocabulary in primary UI; technical terms stay in Settings, the inspector and the docs.

| Today | Proposed |
| --- | --- |
| "Native Decider artifacts select Decision and disable Chat." | "This model can only make decisions. Chat is unavailable." |
| "Run is unavailable while another app operation is busy." | "Stark is busy finishing another task. Run will be available when it finishes." |
| "The retained Qwen3.8 Flash Next (Lily) processor accepts up to 32 million source pixels..." | "Images up to 16,384 px per side are supported." with Details for the rest |
| "GPU memory 87%" | "Memory 58 GB of 96 GB" with a subtle bar and a tooltip |
| "Beginner / Advanced" picker | Tabs inside Models and Connections only; the dropdown is the same for everyone |

## 7. Design system

### Tokens

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--bg` | `#f3f2eb` | `#141614` | Desktop and window background |
| `--surface` | `#fbfaf5` | `#1b1e1b` | Panels, rows |
| `--raised` | `#ffffff` | `#242824` | Dropdown, sheets, cards |
| `--ink` | `#171b19` | `#f1f0e7` | Primary text |
| `--muted` | `#63675f` | `#a3a79c` | Secondary text |
| `--hairline` | `#dedfd4` | `#32362e` | Borders and dividers |
| `--accent` | `#efcc76` | `#efcc76` | Highlight, primary action |
| `--accent-strong` | `#a87a14` | `#efcc76` | Icons, focus |
| `--accent-soft` | `#f5e8c2` | `#3a3218` | Selection, badges |
| `--success` | `#2f6b46` | `#7fc79a` | Ready and connected |
| `--warning` | `#8a5a12` | `#e8b45f` | Paused, near limit |
| `--danger` | `#9d3a30` | `#ef9a8d` | Errors, destructive |

Gold is an accent, not a large surface. Charcoal and paper carry the brand.

### Logo usage

- Use the supplied assets as-is: `Resources/Stark.jpg` for identity, `Resources/MenuBarTemplate.png` for the menu bar.
- Keep clear space of at least half the mark's height on all sides.
- Do not recolour, redraw, crop, or place the mark on a busy background. In dark mode the template menu bar icon may invert as template images normally do; the colour logo is unchanged.
- The wordmark is set in the UI type, not recreated from the image.

### Type, space, motion

- SF Pro for UI and prose, SF Mono for numbers, identifiers and code.
- Scale: 11 caption, 12 label, 13 body, 15 emphasis, 17 section, 20 title.
- 4-point grid: 4, 8, 12, 16, 24, 32.
- Radii: 6 controls, 10 rows, 14 windows and dropdown.
- Motion: 120 ms state changes, 180 ms windows; honour Reduce Motion.

### Components

Button (primary, secondary, ghost, destructive), icon button, badge, capability pill, field, search field, segmented control, list row, card, window, dropdown row, progress, memory meter, ranked bar, empty state, inline callout, disclosure, toast.

## 8. Accessibility and platform behaviour

- VoiceOver labels on every control; decorative logo and dots hidden.
- Keyboard: ⌘P Playground, ⌘M Models, ⌘K Connections, ⌘, Settings, Escape dismisses the dropdown or the focused window.
- Visible focus ring at 3:1 against both themes.
- Body text at least 4.5:1; large text and UI boundaries at least 3:1.
- Status is dot plus word, never colour alone.
- Hit targets at least 28 points; primary controls 32.
- Dynamic Type reflows instead of clipping; Reduce Motion and Reduce Transparency respected.
- Destructive actions confirm with the exact model or harness name.
- No prompt, response, token vector, decision probability, credential or exception dump in logs or diagnostics.

## 9. Rollout plan

| Phase | Scope | Notes |
| --- | --- | --- |
| 0 | Tokens, components, dropdown shell | Split `StarkApp.swift` into `DesignSystem`, `Dropdown`, `Playground`, `Models`, `Connections`, `Settings` |
| 1 | Dropdown: model card, primary actions, harness rows, footer | Retire the global Beginner/Advanced switch; the dropdown is unchanged for everyone |
| 2 | Connections: harness list, detail, app sheets | The core job; Beginner/Advanced tabs over the same data |
| 3 | Playground: single-prompt Chat and Decide, streaming | Remove threads, system prompt and Advanced Options from this window |
| 4 | Models: unified library, inspector, inline add and progress | Beginner recommendations plus the Advanced manager; replaces the four tabs |
| 5 | Settings, Activity inspector, menu bar polish | Generation defaults move here |
| 6 | Accessibility and copy audit | Keyboard and VoiceOver acceptance |

Each phase ships independently. If the worker does not yet stream, the Playground keeps its wait state but gains the new layout and progress line.

## 10. Success measures

- Time to connect a harness, from dropdown click to a successful test.
- Time to first test prompt.
- Share of dropdown tasks completed without opening a second window.
- Error recovery: share of failed requests resolved from the inline action.
- Number of windows opened per task (target: one).
- Share of Beginner users who choose a recommended model or connect an app without switching to Advanced.
- Every primary flow operable by keyboard and VoiceOver.

## 11. Open decisions

1. Playground as a window or a sheet attached to the dropdown? The mockup uses a window so it can stay open beside a harness.
2. Should the dropdown have a quick prompt field, or is one click to the Playground enough? The mockup keeps the dropdown free of chat.
3. Keep the last Playground output until Clear or quit, or clear it when the window closes? The mockup keeps it in memory until Clear.
4. Menu-bar-only, or also show a Dock icon after first run? The mockup assumes menu-bar-first with normal windows.
5. How much of the old Guided Setup survives as an empty-state checklist in the dropdown? The mockup recommends a single "Find a model" action instead.
6. Should each window remember its Beginner/Advanced tab across launches, or reset to Beginner? The mockup keeps the choice while the window is open.
7. Should Beginner in Models also hide models above the Mac's comfortable memory, or show them with a warning? The mockup shows every installed model with its size.
