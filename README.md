# piccosta

The piccosta research harness is a new standard for LLM harnesses.
Created to make coding agents more reliable in research, turned into a highly performant Rust-based harness for multi-agent management, context and compaction reliability, cost and tool efficiency, customization, and low system resource usage. It is an active area of research.

piccosta is one agent harness for every model you use:
- Gemini on your Google AI Ultra plan (`google-ai-ultra`, native `google-interactions` API via your `pi` sign-in);
- GPT through your Codex login (your ChatGPT plan);
- Claude through your Claude Code login (your Claude plan);
- Antigravity (`agy-stream` headless bridge or `agy acp`);
- opencode and opencode-go models;
- Google Gemini API (`google-generative-ai`) and any OpenAI/Anthropic-compatible endpoint (BYO or local).

It stores no plan credentials of its own. It uses existing logins on your device. It has one session format, a terminal UI, a print mode for scripts, pi's JSON RPC protocol, and ACP (for Zed and other editors). It is written in Rust, initially based on the [pi coding agent](https://github.com/earendil-works/pi) and substantially rewritten and extended.

*To install see below, or paste this to your coding agent:*

*Install piccosta (https://github.com/Synoros-io/piccosta) on this machine by following its README: put the release binary on my PATH, or build it if there's no release for this platform. Run `piccosta auth status`, and tell me how to log in to any account it doesn't find. Set `defaultProvider` and `defaultModel` in piccosta's settings.json to a model I'm logged in to. If I use Zed, set it up with `piccosta zed`. Finish with `piccosta -p "say hello"` to show it works.*

## Features

### Models

- **Google AI Ultra (`google-ai-ultra`)**: native stateless SSE against the Google Interactions API (`google-interactions`), reading `~/.pi/agent/auth.json` read-only and delegating OAuth/DPoP refresh and catalog discovery to `pi` (`pi auth login google-ai-ultra`). Full piccosta parity: system prompt, `python` tool mode, Tier 1 `curate` compaction, and thinking-signature replay across Gemini 4 Neon, Gemini 4 Hydrogen, Gemini 4 Carbon, and Gemini 3.5 Flash-Lite.
- **GPT (`openai-codex`)**: through your Codex login over the Responses API, with a WebSocket transport that falls back to HTTP streaming. `"serviceTier": "priority"` asks a Codex model for its fast mode.
- **Claude (`claude-bridge`)**: through your Claude Code login with piccosta's own prompt and tools.
- **Antigravity (`agy-stream` and `acp`)**: native headless `agy --input-format stream-json` bridge (`"api": "agy-stream"`) or ACP (`"api": "acp"`). Uses Antigravity's own native tools by default (opt-in `python` over MCP) while piccosta supplies the doc contract, warm `--conversation` Tier 1 curation (91–99% cache hit), prefix-anchored multi-chapter pinning across rotations before Antigravity's 400k wipe, incremental step saving, and gentle Esc (message stop without killing subagents) vs. second Esc (hard stop). `interactiveOnly` keeps an external agent to user-picked interactive sessions.
- **opencode-go**: models over OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Google generateContent (including 5m/30m/1h prompt-cache pricing).
- **Google Gemini API & BYO endpoints**: `/models add` or `piccosta models add <url>` (see [Your own models](#your-own-models)). Gemini API keys use `x-goog-api-key` and auto-discover chat/reasoning models.
- New models show up automatically: each account's model list is fetched at startup and with `/models refresh`; per-model overrides go in `models.json` (`modelOverrides`, pi's format).
- One thinking scale, `off` to `max`.

### Python code mode

- **Default (`python.mode: "offer"`)**: piccosta exposes a persistent `python` tool alongside the standard direct tools (`read`, `bash`, `edit`, `write`, `context`, `subagent`, `sessions`, `ledger`, web tools). Models can batch reads, searches, loops, and filtering into a single Python program where only printed output enters context (full tool outputs are logged) and variables/imports persist between turns, while direct tools remain available whenever a single call is simpler.
- Set `"python": {"mode": "only"}` in `settings.json` to hide the wrapped tools behind `python` alone (keeping direct top-level tools like `say` or `computer` exposed), `"off"` to disable `python`, or an object mapping `provider/id` glob patterns to modes. Read-only subagents never receive `python`.

### Two-tier compaction & self-managed context

- **Tier 1 Span/Phase Condensing (default: `compaction.prune.mode = "curate"`)**: before lossy Tier 2 compaction ever runs, piccosta launches a non-blocking warm background curation pass at `compaction.prune.at` off the live cached prefix (keeping exact live thinking level so prompt cache hits 95–99%). Finished multi-turn phases—including bulky background job reports, old tool calls (`python`/`write`/`edit`), and stale back-and-forth—are condensed into provenance-locked `[condensed]` chapters while keeping the latest human turn, protected recent tail, and unread tool results verbatim. Commits atomically only if post-prune context clears the `<80%` low-water mark with `>= 20%` net savings; stale encrypted thinking on altered prefixes is stripped on replay (`google-interactions`, `google-generative-ai`, and `anthropic-messages`).
- **Model-triggered warm background compaction fork (`context(action="compact", focus="...")`)**: when context nears ~80–85% of the prune/compact mark at a natural phase boundary (or before starting a long background job), the foreground model can spawn a non-blocking warm background compaction fork from the current cache point with an explicit `focus` of verbatim facts/rules to preserve. The foreground keeps working with zero pause, and when the fork finishes piccosta swaps in the condensed prefix while preserving all newly appended foreground work intact—with `prune.at` / `compactAt` remaining the automatic safety net.
- **Decoupled pruning & compaction thresholds**: set `compaction.prune.at` (or per-model `compaction.modelOverrides["provider/id"].pruneAt`) below `compaction.compactAt` so Tier 1 condensing keeps large-window sessions lean (e.g., pruning at 375k while reserving Tier 2 full compaction for 500k only if pruning cannot reclaim room).
- **Tier 2 chronological compaction**: when pruning cannot bring context under threshold (or on `/compact`), piccosta summarizes older turns chronologically with verbatim user task pins and the project's ledger entries, hardened against late unverified inferences overriding earlier user constraints.
- **Self-managed `context` tool & context meter**: models see a one-line per-turn status (`context.meter`: tokens, window, prune/compact targets, turn count, cost, elapsed time) and can inspect, prune, condense, or trigger warm background compaction via `context` (`list`, `read`, `replace`, `omit`, `condense`, `compact`; edits are append-only `ContextEdit` entries leaving the journal intact).
- **Idle compaction**: idle sessions compact before their prompt cache expires (`compaction.idle`, `compaction.idleMinTokens`, `compaction.cacheSeconds`).
- **TUI visibility**: full scrollback stays readable across compaction, and compaction summaries, trigger reasons, and Tier 1 prune details are surfaced inline.

### Model scale

Sliding scale: `critical`, `general`, `review`, `reading`, `bugs`, `search`, `tests`, `visual`, `prose`, `monitoring`, and `exploration`.
- Plan usage (Codex, Claude, opencode-go) is tracked and shown in the pane header and `/usage`; past `lowUsagePercent` (80) of a window, picks prefer another plan.
- Any provider you aren't logged in to is skipped automatically; a kind with no connected model falls back to the session or default model.
- `/scale` shows it, `/scale edit` edits `scale.json`, `/scale <kind> <model[:level]>` sets one kind; `--use <kind>` starts a session on its pick.

### Sessions working with sessions

- There are no managers or advisors: every session can list, read, start, message, stop, and close sessions in any project (`sessions`), on any model or kind of work, check costs, and send desktop notifications.
- One session host (`piccosta service`) per account runs active sessions in the background; TUI windows attach live and `piccosta service restart` drains active turns and restarts cleanly.
- Sessions it starts (its lanes) are real sessions that keep running on their own; it hears each of their turns and reports, and the session host keeps it running while it has lanes out.
- The assistant: a standing background session (`piccosta assistant`, or `"manager": {"autostart": true}`); talk to it in the sidebar or with `piccosta tell <text>`.
- Check-in timers: a session sets a message to itself (`in` or `at`, optional `every`) instead of polling; they survive restarts and are delivered to idle sessions too.
- `/timer <interval> <prompt>`: your own timer on the shown session (`30m`, `2h`, `5s`); fires only when the session is idle; `/timer` lists, `/timer off [id]` cancels.
- Slow commands always go to the background (`PICCOSTA_LONGCMD_SOFT_S`, default 2s).
- Each project has one append-only ledger its sessions share (`ledger append`, `ledger search`; older halves archived monthly); recent entries from both the repo `ledger.md` (stopping at the git root) and the project's piccosta ledger are injected into `<project_recent>` and carried across compaction and Tier 1 prune boundaries.
- Sessions are told to ask before spending plan quota (`manager.askBeforePlanQuota`).
- Intent reviewer (TUI): `/align <interval> [count]` schedules reviews against your dated instructions on the session's own model and plan, notifying you on drift; `/align` lists, `/align off [id]` cancels, Esc stops a running one.

### Pairs and trios

Run two models together in one chat:
- `/pair <model>` (`--pair`): two models go back and forth until each ends a reply with `[done]`, or `pairRounds` (10) is reached.
- `/trio <model>` (`--trio`): the second model checks the answer once, then waits for you.
- `/pair off` or `/trio off` returns to one model. Works across providers, in print mode, and in sessions started by others.

### Subagents

- Hand a task to a kind of work on the scale; it runs in its own piccosta process with its own saved session.
- Unconnected models are skipped; a failed run falls back to the next model.
- Subagents appear under their parent in the sidebar, where you can follow them live.
- Add your own kinds in `scale.json`.

### Voice calls (BYO)

- `/call [--fast] [--no-filler]` (`piccosta call`) starts a voice call on any session using bring-your-own speech programs configured under `voice` in `settings.json` (`listen`, `hear`, `filler`, `speak`, `capture`, `play`).
- Push-to-talk (`piccosta voice start` / `piccosta voice stop`) or hands-free turns; `--fast` lowers thinking/uses fast tier for the call; `--no-filler` disables filler speech.

### Terminal UI

- Sidebar of sessions grouped by project; drag borders or use keyboard shortcuts to resize, F9 to toggle sidebar. Up to four panes; `/layout` switches grid, rows, or columns.
- Ctrl+N starts a session in any directory with flags (`myproject --use critical --pair <model> --name "lane A"`).
- Pane contents, scroll, unsent input, and open sessions are restored by `piccosta -c`; `/restart` relaunches on a fresh binary while sessions stay running in the session host.
- Session list searched with Ctrl+S, `/resume all`, `-r <id or name>`, `-c`.
- A session index makes `sessions`, ACP, TUI, and usage/cache listings fast on large histories.
- Multiple windows can attach to the same running session live (`piccosta tui`, `piccosta open <id or name>`, `piccosta restart`).
- `--single`: terminal UI on one session with no sidebar; `--inline` draws in the terminal's scrollback instead.
- `/fast on|off`: fast mode on Codex and Claude from the next request.
- Enter queues a message, Esc stops the run, Ctrl+X Ctrl+S sends the queue, ↑ takes it back, Ctrl+C stops/clears/quits.
- Mouse: drag copies, double-click selects a path, triple-click a line, right-click pastes; works over ssh.
- Typeset math: formulas rendered as images in Ghostty, kitty, and WezTerm (including through tmux), Unicode elsewhere.
- `/scratch`: a Markdown scratchpad pane beside your sessions with math and local image rendering (F6 to focus, Ctrl+E to append, F2 or `/scratch edit` for `$EDITOR`).
- Commands: `/model`, `/effort`, `/compact`, `/autocompact`, `/new`, `/clear`, `/fork`, `/rewind`, `/rename`, `/close`, `/delete`, `/status`, `/context`, `/usage`, `/cost`, `/scale`, `/diff`, `/copy`, `/export`, `/init`, `/review`, `/agents`, `/ps`, `/stop`, `/call`, `/keys`; `/help` lists the rest.

### Agent loop

- Commands running past two seconds move to the background and report back as a message (`PICCOSTA_LONGCMD_SOFT_S`).
- Stops a response that keeps repeating itself, and the same tool call with the same result five times in a row.
- `--tools a,b` or `-xt a,b` includes or excludes tools; `--no-tools` for none; `--no-session` keeps the session in memory only.
- `--append-system-prompt <text or file>` (repeatable) adds to the system prompt; `SYSTEM.md` in the agent dir replaces the base prompt and `APPEND_SYSTEM.md` adds to it.
- Optional user-supplied constitution file: set `"constitution": "/path/to/file.md"` in `settings.json`, or `PICCOSTA_CONSTITUTION_FILE` / `PICCOSTA_CONSTITUTION` (off by default; no built-in constitution ships in the binary).
- `piccosta cache [hours]` reports prompt-cache misses across sessions, and `piccosta telemetry [hours] [--json]` aggregates context composition, meter accuracy, pruning/curation outcomes, and compaction stats across all sessions.
- A watcher stops commands piccosta started if it is killed.
- Retries overloads and dropped connections with backoff; exhausted plan limits fail immediately.
- Failed edits show the closest match; `read` and `bash` suggest nearby paths on typos.
- `AGENTS.md` and `CLAUDE.md` load from the project and ancestor folders (with `@file` import expansion).

### Web tools

- Search through your own SearXNG, or an OpenAI-Responses model (GPT through Codex); no search API key required.
- Pages extracted as Markdown (Readability), PDFs as text, GitHub URLs as shallow clones.
- Long results are stored so the model can page through them.

### Plugins

- Executables in `<agent dir>/plugins/` describe their tools once per session and share one process per plugin per session; a failing plugin doesn't stop the session.
- `plugins.callTimeoutSeconds` sets the call deadline (120, at most 3600).
- Optional Linux computer-use plugin in `plugins/computer` (`piccosta-computer-x86_64-linux`).

### Editors and scripts

- `piccosta -p` answers and exits and reads stdin; `--mode json` prints one event per line; failures exit non-zero.
- `--mode rpc`: pi's JSON RPC protocol for editor/GUI integrations, with approvals in supervised mode.
- `--mode acp`: Agent Client Protocol for Zed and other editors, with Ask, Edits, and Auto modes, diff permission cards, live command output, and model/thinking pickers.
- Sessions use pi's JSONL format, so every frontend opens the same sessions.

## Performance

Measured on piccosta 0.2.0.

| | piccosta 0.2.0 | pi 1.2.0 | Claude Code 2.1.316 |
|---|---|---|---|
| Whole 20-step run, wall time | 150 ms (140–170) | 1,240 ms (1,230–1,250) | 2,080 ms (2,050–2,190) |
| CPU, user | 50 ms (40–60) | 440 ms (420–450) | 1,390 ms (1,360–1,420) |
| CPU, system | 90 ms (80–110) | 140 ms (130–160) | 370 ms (350–370) |
| Peak memory, largest process | 17.2 MB (15.5–17.5) | 130 MB (129–131) | 237 MB (223–237) |
| Peak memory, all its processes | 26.6 MB (22.7–27.0) | 128 MB (128–130) | 250 MB (248–250) |
| Start to first model request | 10.9 ms (10.2–12.7) | 249 ms (239–258) | 284 ms (277–321) |
| Between a response and the next request (runs the tool) | 6.6 ms (6.0–7.4) | 47.8 ms (47.7–48.2) | 67.9 ms (67.3–69.8) |
| Last response to exit | 53 ms (33–61) | 76 ms (58–86) | 98 ms (72–139) |
| `--version` | 2.3 ms | 176 ms | 8.6 ms |
| Terminal UI, idle: memory | 12.2 MB | 129 MB | 148 MB |
| Terminal UI, idle: CPU | 0.3 ms per second | 0.0 ms per second | 3.3 ms per second |
| On disk | one 32 MB static binary | 154 MB, plus Node.js | 314 MB |

## Install

Linux (any distribution): one static x86-64 binary, tested on Arch, Alpine, Debian, and Ubuntu. Needs the `ca-certificates` bundle. Read-only scale kinds run commands in a Landlock sandbox (Linux 6.12 or newer, else set `"readOnly": false` on the kind in `scale.json`).

```sh
mkdir -p ~/.local/bin
curl -fL https://github.com/Synoros-io/piccosta/releases/latest/download/piccosta-x86_64-linux -o ~/.local/bin/piccosta
chmod +x ~/.local/bin/piccosta
```

To build from source you need a recent stable Rust and `musl-gcc` (`musl` on Arch, `musl-tools` on Debian/Ubuntu) for the TLS library's C code:

```sh
git clone https://github.com/Synoros-io/piccosta && cd piccosta
rustup target add x86_64-unknown-linux-musl
cargo build --profile dist --target x86_64-unknown-linux-musl -p piccosta
ln -s "$PWD/target/x86_64-unknown-linux-musl/dist/piccosta" ~/.local/bin/piccosta
```

`cargo build --release -p piccosta` builds faster against your own glibc.

macOS and native Windows platform support is implemented in source and builds with `cargo build` (requires CMake and a C compiler, plus Git for Windows / `shellPath` on Windows; not yet verified on real macOS/Windows hardware—contributors testing macOS or Windows builds and CI release targets are very welcome). Read-only kinds run without Landlock there; plugins on macOS contain by process group only.

Log in with each account's own tool and check that piccosta finds the logins:

```sh
pi auth login google-ai-ultra  # for google-ai-ultra/* models (Gemini 4 on Google AI Ultra)
codex login                    # for openai-codex/* models
claude auth login              # for claude-bridge/* models
opencode auth login            # or set OPENCODE_API_KEY, for opencode-go/* models
piccosta auth status
```

Then set `defaultProvider` and `defaultModel` in `settings.json` (see [Settings](#settings)), or pick with `/model`. Google AI Ultra tokens are read read-only from `~/.pi/agent/auth.json` (with DPoP refresh delegated to `pi`), Codex tokens from `~/.codex/auth.json` (`$CODEX_HOME`), and opencode keys from its auth file or `OPENCODE_API_KEY`.

## Use

```sh
piccosta                                     # the terminal UI, on your default model
piccosta --model google-ai-ultra/gemini-4-neon --thinking high
piccosta --model openai-codex/gpt-6.2-sol --thinking xhigh
piccosta -c                                  # this directory's most recent session
piccosta -r                                  # pick a session to resume (or -r <id or name>)
piccosta -p "summarize README.md"            # answer and exit; stdin is read too
piccosta -p --mode json "..."                # one event per line, for scripts
```

`piccosta --help` lists every flag; `/help` lists every key and command. Add `--yolo` (or `"yolo": true` in `settings.json`) to skip tool permission prompts.

Inside tmux, so images, Shift+Enter, and focus changes get through, add to `~/.tmux.conf`:

```
set -g allow-passthrough on
set -g extended-keys on
set -g extended-keys-format csi-u
set -g focus-events on
```

## In an editor

```sh
piccosta zed [dir]    # opens Zed with piccosta as its agent, adding it to Zed's settings first
```

If Zed isn't on your PATH: `"gui": {"zed": "/path/to/zed"}` in `settings.json`.

By hand, Zed's `settings.json`:

```json
"agent_servers": {
  "piccosta": { "type": "custom", "command": "/path/to/piccosta", "args": ["--mode", "acp"] }
}
```

## Your own models

```sh
piccosta models add <base-url> --name myserver
piccosta models add <base-url> --name myserver --key-env MYSERVER_API_KEY
your-key-command | piccosta models add <base-url> --key-stdin
piccosta models remove myserver
```

`/models add` and `/models remove <name>` do the same in the terminal UI. The CLI also takes `--key-command CMD` and `--api`. A pasted or piped key goes in `login/auth.json` (mode 0600), bound to that URL's origin; `models.json` refers to it as `"apiKey": "@stored"`.

`models.json` in the agent dir:

```json
{
  "providers": {
    "myserver": {
      "baseUrl": "https://your-host/v1",
      "api": "openai-completions",
      "apiKey": "$MYSERVER_API_KEY"
    }
  }
}
```

- `api`: `openai-completions`, `openai-responses`, `anthropic-messages`, `google-generative-ai`, `google-interactions`, `agy-stream`, or `acp`.
- `apiKey`: `@stored`, `$VAR`, or `!command` (15-second deadline); omit it for a server with no key.
- `models`: optional list, `[{"id": "my-model", "contextWindow": 128000, "maxTokens": 8192}]`; without it, `<baseUrl>/models` is used.
- Antigravity headless bridge: `{"api": "agy-stream", "command": ["agy"], "modelFilter": "^gemini-"}` (or ACP: `{"api": "acp", "command": ["agy", "acp"], "interactiveOnly": true}`). Optional `yoloArgs` are appended to `command` only in yolo mode.
- Google AI Ultra `pi` binary override (optional, defaults to `pi` on PATH): `{"google-ai-ultra": {"command": ["/path/to/pi"]}}` in `models.json`, or `"pi": {"command": ...}` in `settings.json`, or `$PICCOSTA_PI_BIN`.

Models appear as `myserver/<id>`: `/model`, or `piccosta -m myserver/my-model`.

## Settings

Files live in `$PICCOSTA_AGENT_DIR`, else `$XDG_DATA_HOME/piccosta/agent`, else `~/.local/share/piccosta/agent` (`%APPDATA%/piccosta/agent` on Windows): `settings.json`, `models.json`, `scale.json`, sessions, and the fetched model lists. macOS sockets use `$PICCOSTA_RUNTIME_DIR` (default `$XDG_DATA_HOME/piccosta/run`).

`settings.json` keys: `defaultProvider`, `defaultModel`, `defaultThinkingLevel`, `modelThinkingLevels`, `compaction`, `context`, `python`, `yolo`, `constitution`, `retry`, `shellCommandPrefix`, `shellPath`, `transport`, `manager`, `voice`, and `gui`. A project's `.piccosta/settings.json` is merged over them, except agent-only keys (`computer`, `clipboard`, `voice`).

- `python.mode` (`"offer"`): `"offer"` exposes the persistent `python` tool beside direct tools; `"only"` hides wrapped tools behind `python`; `"off"` disables `python`. Accepts a string or a map of `provider/id` glob patterns to modes. `python.command` defaults to `"python3"`.
- `compaction`:
  - `enabled` (`true`), `reserveTokens` (`16384`), `keepRecentTokens` (`20000`), `compactAt` (optional token cap for Tier 2 compaction), `idle` (`true`), `idleMinTokens` (`200000`), `cacheSeconds`.
  - `prune`: `mode` (`"curate"`, `"auto"`, or `"off"`), `at` (optional token threshold to run Tier 1 pruning ahead of `compactAt`), `share` (`0.85`), `minTokens` (`600`), `protectTurns` (`2`), `headChars` (`1000`), `tailChars` (`1000`), `maxNoteChars` (`1200`), `waitMs` (`60000`).
  - `modelOverrides["provider/id"]`: per-model overrides for `compactAt`, `pruneAt`, `reserveTokens`, `keepRecentTokens`, `idleMinTokens`, `cacheSeconds`.
- `context`: `meter` (`true`, one-line per-turn context/turn/cost status) and `editable` (`true`, enables the `context` tool).
- `yolo` (`false`): skip tool approval prompts by default (same as `--yolo`).
- `constitution`: optional path to a custom prompt file (off by default).
- `models.freshSeconds` (`900`), `models.timeoutSeconds` (`10`), `models.codexClientVersion`.
- `auth.commandTimeoutSeconds` (`15`): bound for `!command` key lookups.
- `computer` and `clipboard` are agent-only: project settings cannot override them. Computer use is the optional Linux plugin (`computer.dataDir`, `computer.mounts`, `computer.commands`, `computer.xvfb`, `computer.accessibilityConfig`).
- `clipboard.copy` and `clipboard.paste`: objects with `clipboard` and `primary` argv arrays (falls back to Wayland `wl-copy`/`wl-paste`, X11 `xclip`/`xsel`, and terminal OSC 52).
- `web.github.hosts` (`["github.com", "www.github.com"]`), `web.acceptLanguage` (`en-US,en;q=0.9`), `web.fetch.maxSizeMB` (`5`).
- `usage.refreshSeconds` (`300`): how often plan usage is polled.
- `scratchpad.path`, `scratchpad.sharedAcrossWorktrees`: where the scratchpad lives (default: one per folder, outside the repo).
- `keys`: named TUI keybindings; F1 or `/keys` opens the interactive keybinding editor.
- `recent.ledger` (`ledger.md`): attaches up to 8,000 characters from the end of the nearest repo `ledger.md` (stopping at the git root) plus the project's piccosta ledger; refreshed at session start, compaction, model change, and Tier 1 prune boundaries. Disabled with `--no-context-files`.
- `intentReview`: `model`, `maxChars` (`96000`), `outputTokens` (`8192`), `seconds` (`180`), `outputChars` (`65536`), `overlap` (`12`), `outcomeChars` (`2048`).
- `models.json` `compat.reasoningReplayField`: the field a model's thinking is sent back in.
- `clientId` and `tokenUrl` in the `openai-codex` entry of `login/auth.json`: replace OpenAI's refresh client and endpoint.

## License

piccosta is FSL-1.1-ALv2, licensor Synoros. `LICENSE.md` has the license and the notices of the MIT projects piccosta is based on (pi, pi-web-access, pi-claude-bridge, cc-session-io).
