# AGENTS.md

This file guides AI coding tools working in this repository.

## Where to Start

1. Read `PLAN.md` for current phase status and handoff notes.
2. Read this file for project conventions, the Rustlab language reference, and content format rules.
3. Check the target phase's **Handoff Notes** in `PLAN.md` before starting work.
4. Update `PLAN.md` when completing a lesson or pausing mid-phase.

---

## Project Purpose

`rustlab_llm` is a self-contained tutorial series for building large language models from first principles, using [Rustlab](../rustlab) as the scripting and visualisation environment.

Each lesson pairs step-by-step mathematical theory with runnable Rustlab scripts and integrated notebooks that produce visualisations. The series builds from raw probability and linear algebra to a complete GPT-style decoder — nothing is a black box.

**Curriculum status:** 27 notebooks (Lessons 00–26), all complete. Lesson 00 is the course map. Phases 1–8 (Lessons 01–23) cover the nanoGPT / *Attention Is All You Need* baseline end-to-end: Lesson 22 derives the full analytical backward pass through the Lesson 13 block (the shared `lib/transformer.rlab`), and the Lesson 23 capstone trains the full architecture end-to-end (PPL → 1.00008 on a corpus whose optimal-bigram floor is ≈ 1.47). Phase 9 (Lesson 24) covers RoPE, RMSNorm, SwiGLU, GQA; Phase 10 (Lesson 25) SFT and DPO; Lesson 26 quantisation and fixed-point inference. Phases 11–15 (2026-09-27) moved the toolchain to rustlab 0.3.7, introduced `lib/`, renumbered 22–25, and re-centred every lesson on the **Engineering Lenses** (Signals / Systems / Information, see below) per `docs/proposal-2026-09-27-ee-controls-it-revision.md`; the record is in `PLAN.md`. A standalone, `make`-driven tutorial (`tutorial/sherlock/`, Phase 16) pre-trains, fine-tunes, distils and queries a character-level GPT on *The Adventures of Sherlock Holmes* with `lib/gpt.rlab`; `docs/sherlock-performance-and-rustlab-requests.md` records its throughput and the upstream asks.

**Learning goal:** Derive every core LLM algorithm — tokenisation, attention, transformer blocks, training, fine-tuning, and inference — with working code and plots at each step. Follows the architecture of [nanoGPT](https://github.com/karpathy/nanoGPT) through Phase 8 and extends it through Phases 9–10.

**Prerequisites:** Linear algebra, basic probability and information theory. No deep learning background required.

This repo is **independent from rustlab** — never modify `../rustlab` from here. If a needed function is missing, add a workaround in the script with a `# TODO: replace with built-in <name> once available` comment and note it in the Rustlab Recommendations section below.

---

## Repository Layout

This repo follows the [Rustlab lesson-site pattern](../rustlab/docs/lesson-site-pattern.md) — sources flat in `notebooks/`, rendered output committed to a top-level `book/`, optional `.rlab` scripts in `lessons/<slug>/`.

```
notebooks/
  _authoring.md          # editor-facing notes (`_` partials are not rendered; since rustlab 0.3.9 a README.md *would* be)
  NN-topic-slug.md       # source notebooks — prose + math + ```rustlab``` blocks

lessons/
  README.md              # explains the .rlab-script convention
  NN-topic-slug/
    *.rlab                  # standalone shell-runnable rustlab scripts
    *.svg|*.png|*.html   # script artefacts (gitignored)

lib/
  transformer.rlab       # causal_mask, sinusoidal_pe, mha_block_forward (L13/14),
                         # transformer_forward/backward + AdamW + schedule (L22/23/25)
  sampling.rlab          # sample_categorical, topk_mass, topp_mass (L21/23)
  bigram_lm.rlab         # train_bigram_lm — the Lesson 18 model used by L20/21
  info.rlab              # entropy_bits/nats, cross_entropy_bits, kl_bits, row_entropies_bits, ppl_from_nats
  gpt.rlab               # trainable decoder-only GPT of any depth / head count (L14 forward,
                         # L15/22 backward, AdamW, schedule, clipping, generation, encode/decode)
                         # — used only by tutorial/sherlock/; API summary in its header

tutorial/
  sherlock/              # standalone tutorial (Phase 16): config.rlab, prepare_corpus.py (Python,
    README.md            #   stdlib only), train / generate / sft / qa_pairs / distill / benchmark
    data/adventures.txt  #   .rlab, test_gpt_lib.rlab; corpus committed, ids.csv / vocab.rlab /
    checkpoints/         #   checkpoints / figures / logs gitignored. Driven by `make sherlock-*`.

book/                    # rendered output for GitHub display
  README.md              # hand-written GitHub landing page
  NN-topic-slug.md       # rendered notebook with inline ![](plots/...) SVGs (committed)
  plots/NN-topic-slug/   # captured figures (committed)
  index.html             # auto-generated entry page (gitignored)
  NN-topic-slug.html     # interactive Plotly per-notebook (gitignored)

PLAN.md                  # phase status, handoff notes
README.md                # project overview + lesson roadmap
Makefile                 # notebooks / html / lesson-NN / sherlock-* / clean
```

There is no per-lesson `lesson.md` — the notebook *is* the lesson (theory, code, plots, exercises in one file). When `.rlab` scripts mirror notebook code blocks, they live under `lessons/<slug>/` and call `savefig("foo.svg")` next to themselves (artefacts gitignored).

---

## Running

All commands run from the project root:

```bash
make                    # show help
make all                # render committed book/<slug>.md + interactive book/*.html
make notebooks          # render book/<slug>.md from notebooks/<slug>.md (markdown)
make html               # render book/index.html + per-notebook html (gitignored)
make notebooks-check    # CI drift guard: fails if book/ is out of sync with sources
make validate           # lint rendered markdown via `rustlab-notebook validate` (markdownlint-cli2)
make lesson-01          # run only lesson 01's .rlab scripts (pattern target: lesson-NN for any 01–26; fails on the first script error)
make clean              # delete the interactive HTML build and .rlab artefacts
make sherlock-quick     # Sherlock tutorial: every stage with the 15-second preset -> tutorial/sherlock/report.md
make sherlock           # same with the selected preset (default model: ~2 min on rustlab 0.3.64); stages: sherlock-data / -train / -generate / -sft / -distill / -report
make sherlock-ask Q="Who is the woman?"   # question to the fine-tuned model; make sherlock-chat for an interactive session; make sherlock-canon-data + PRESET=canon for all nine books; also sherlock-status / -doctor / -preset / -bench / -test / -clean
make perf LABEL=iter01 NOTE="..."         # performance flywheel: measure + gate + record perf/history, perf/reports (also perf-check / perf-gate)
```

The notebook render is directory-mode: `rustlab-notebook render notebooks --format markdown --output book` produces `book/<slug>.md` plus `book/plots/<slug>/plot-N.svg` for each lesson. A repo-root `rustlab.toml` sets `[notebook] jail_root = "."` so notebook blocks may `run "../lib/<name>.rlab"` (without it, 0.3.7+ jails notebook file I/O to the collection root by default; `--jail-root` on the CLI still overrides). Keep the quoted form `run "../lib/x.rlab"` — bare and paren forms do not parse yet. The hand-written `book/README.md` is preserved because the source tree has no `README.md` (rustlab 0.3.9 renders a source `README.md` as a notebook and would overwrite the landing page; the editor notes therefore live in `notebooks/_authoring.md`). Note: as of rustlab 0.3.4 (May 2026) the renderer is a separate binary `rustlab-notebook` — the old `rustlab notebook ...` subcommand has been removed. `make notebooks` is updated accordingly. Lesson wikilinks show target titles since 0.3.99 in HTML; `--format markdown` does not yet apply titles, so committed `book/` pages stay title-less.

`make validate` shells out to `rustlab-notebook validate -f markdown notebooks`, which re-renders every notebook to a temp dir and pipes it through `markdownlint-cli2` using the project-root `.markdownlint-cli2.jsonc` (mirrors rustlab's own noise floor plus `MD024: { siblings_only: true }` so the curriculum's repeated `### Theory` H3s under distinct H2 parents pass). Install the linter with `npm i -g markdownlint-cli2`; without it, validate reports SKIPPED rather than failing. HTML / LaTeX / PDF validation are opt-in via `-f html|latex|pdf` and require additional linters (`vnu` + JRE, `chktex`, `qpdf`/`pdfinfo`).

**Standalone tutorial.** `tutorial/sherlock/` is a `make`-driven set of scripts, not a notebook. `make sherlock-quick` (15-second preset) and `make sherlock` (selected preset) run every stage in order — `sherlock-doctor` (toolchain check), `sherlock-data` (`python3 prepare_corpus.py data/adventures.txt`, once; rustlab cannot read text files or convert characters to codes, so this step is Python, standard library only), `sherlock-train`, `sherlock-generate`, `sherlock-sft`, `sherlock-distill`, `sherlock-report` — and every stage target is `cd tutorial/sherlock && rustlab run <script> --plot none 2>&1 | tee <stage>.log` so the scripts' relative paths (`config.rlab`, `data/`, `checkpoints/`, `../../lib/gpt.rlab`) resolve and the logs survive. `make sherlock-status` summarises the logs and checkpoints of a running or finished run (the training log itself prints `[percent done  ETA]` every `log_every` steps); `make sherlock-report` assembles `tutorial/sherlock/report.md` from the logs and figures (`report.py`); `make sherlock-ask Q="…"` writes `question.rlab` and runs `ask.rlab` against the SFT checkpoint; `make sherlock-chat` runs `chat.rlab`, an `input(prompt, "s")` loop (rustlab ≥ 0.3.104) that loads the SFT and pre-trained checkpoints once and answers questions, continues text with `/gen <text>` (τ = 0.6, `/temp` changes it), blocks repeated n-grams (6 chars for answers, 12 for `/gen`) to stop greedy loops, and exits on `/quit`, `/exit` or end of input. `make sherlock-canon-data` downloads the other eight Holmes books from the PGLAF Gutenberg mirror into `data/canon/raw/` (gitignored) and writes `data/canon/ids.csv` with `prepare_corpus.py --vocab data/vocab.rlab` (3.72 M chars, same 77-symbol vocabulary, so `data/vocab.rlab` serves both corpora); `PRESET=canon` trains the large model on it into `checkpoints-canon/` (measured 2026-11-29 on 0.3.104: 2.69 M params, 20,000 steps in 4,575 s, 16,000 tok/s falling to ≈ 5,000 mid-run; held-out 1.744 bits/char, flat at the end while train reached 1.525; SFT (old recipe) 45 / 46, forgetting +0.31 bits/char; distilled student 3.488 vs 3.408 hard-target, no gain with the current `C_kd`). All knobs are fields of the struct `C` in `tutorial/sherlock/config.rlab`, which ends with `run "preset.rlab"` so a preset copied from `presets/` (`make sherlock-preset PRESET=quick|large|canon|default`) has the last word; the `quick` preset trains into `checkpoints-quick/` and sets `C.sft_steps = 800`; the optional fields `C.sft_steps` / `C.sft_eta` / `C.sft_wordings` / `C.kd_steps` let a preset scale the SFT and distillation stages (`quick` sets `sft_wordings = 1`), whose other knobs live in the `C_sft` / `C_kd` structs at the top of their scripts. A complete default run (811 k parameters, 3,000 steps, 1,216 s at 2,527 tok/s on a 14-core laptop, 2.203 held-out bits/char; SFT 43 / 46 answers, +0.24 bits/char forgetting; distilled student 3.420 vs 3.439 bits/char hard-target) is committed under `tutorial/sherlock/example-run/`. `qa_pairs.rlab` holds 46 facts × 4 trained wordings (184 prompts, fact-major, one answer per fact; `qa_per_fact()` = 4) plus `qa_test_table()`, one held-out rewording per fact; `sft.rlab` trains on the first `C_sft.wordings` wordings (default 4) for 800 steps in a shuffled order and reports accuracy on the originals, on all trained wordings and on the held-out rewordings (canon model: 45 / 46, 173 / 184, 31 / 46 vs 9 / 46 with the old one-wording 300-step recipe; default model 35 / 46, 135 / 184, 11 / 46 vs 40, 55, 3). After any change to `lib/gpt.rlab`, run `make sherlock-test` (finite-difference gradient check on every parameter block). The tutorial page is `tutorial/sherlock/README.md`; measurements and rustlab requests are in `docs/sherlock-performance-and-rustlab-requests.md`.

**`lib/gpt.rlab` API** (every function takes the `cfg` struct from `gpt_config`): `gpt_config(V, d, L, H, d_ff, T_max)`, `gpt_init(cfg, std)`, `gpt_n_params(cfg)`, `gpt_flatten(P, cfg)` / `gpt_unflatten(theta, cfg)` (`gpt_flatten_tail(P, tail)` appends values in the same concatenation), `gpt_wd_mask(cfg)`, `gpt_forward(ids, mask, P, cfg) -> [logits, L, cache]`, `gpt_dlogits(ids, mask, logits, total)`, `gpt_backward(ids, dlogits, cache, P, cfg) -> G`, `gpt_loss(ids, P, cfg)`, `gpt_grad_flat(ids, mask, P, cfg) -> [g, L]` (the `parmap` worker), `gpt_adamw(theta, g, m, v, eta, step, b1, b2, eps, wd, wd_mask)`, `gpt_lr(step, n_steps, warmup, eta_max, eta_min)`, `gpt_clip(g, max_norm) -> [g, norm]`, `gpt_next_dist(prefix, P, cfg, tau)`, `gpt_sample(p)`, `gpt_topk(p, K)`, `gpt_generate(P, cfg, prompt_ids, n_new, tau, K_top)` (`tau <= 0` greedy, `K_top = 0` no truncation), `gpt_encode(str, vocab_chars)`, `gpt_decode(ids, vocab_chars)`; internals `gpt_rows` / `gpt_cols` (broadcast a vector over rows / columns with `outer`, because `repmat` of a bare vector tiles sideways), `gpt_ln_fwd` / `gpt_ln_bwd`, `gpt_gelu_grad`. Parameters of layer `l` are rows `(l-1)*d+1 .. l*d` of the stacked matrices (`Wqkv`, `Wo`, `W1`, `W2`, …); the cache holds every forward intermediate the backward pass needs.

Single script:
```bash
rustlab run lessons/01-tokens-and-encoding/char_frequencies.rlab
```

Interactive REPL:
```bash
rustlab
```

---

## Notebook Format (`notebooks/<slug>.md`)

Use GitHub-flavored Markdown with LaTeX math: `$inline$` and `$$block$$`. Each notebook follows this structure:

1. `# Lesson NN: Title` — H1, no suffix
2. Brief motivation paragraph
3. `## Learning Objectives` — 3–5 bullets
4. `## Background` — prerequisite knowledge assumed for this specific lesson
5. Pure-reference H2s when needed (formal definitions, vocabulary tables, dimension conventions) — these stay flat with no H3 split
6. One H2 per concept, each split into `### Theory` (prose + math, no code) and one or more `### Example — <descriptor>` (rustlab block plus a short setup paragraph). One H3 per logically distinct example — if a concept has both a frequency bar chart and a one-hot heatmap, each gets its own `### Example — ...`. The H3 markers should always be present so readers can tell theory from examples at a glance; only genuinely all-reference sections keep flat H2s
7. `## Key Takeaways` (optional) — short summary
8. `## Standalone Scripts` — table referencing the parallel `.rlab` files
9. `## Expected Numerical Outputs Summary` — Markdown table of every `print()` value students should see
10. `## Exercises` — 3–5 follow-up questions or script modifications
11. `## What's next` — one paragraph forward link to the next lesson

**Authoring rules (renderer-specific):**

- Variables persist across ` ```rustlab ` blocks within a notebook — define `[X, Y]`, `vocab_size`, etc. once, reuse below.
- **Shared code:** pull a library in with a hidden block placed before first use — `<!-- hide -->` then a ```` ```rustlab ```` block containing `run "../lib/transformer.rlab"` (quoted path). Do **not** `run` a lesson script from a notebook: a `run` nested inside that script resolves relative to the *notebook* directory and escapes the jail. Notebooks carry their own short, library-based code blocks that parallel the scripts.
- **One captured plot per code block** in markdown output. Side-by-side panels must be built with `subplot(rows, cols, idx)` inside a single `figure();` in one block (heatmap subplots export correctly since 0.3.7). `<!-- grid: N -->` affects HTML only.
- Heatmaps colour by signed value (0.3.7) — plot signed matrices directly; never shift them non-negative.
- The renderer captures the active figure automatically. **Don't** call `savefig()` inside notebook code blocks.
- Use `figure();` (not `clf;`) at the start of each plot block — **with the semicolon**: an unsuppressed `figure()` echoes its integer handle into the captured output, and the handle increments across the whole directory render, so one bare `figure()` puts a meaningless (and render-order-dependent) number in the book. Same rule for `histogram(...);`, which otherwise echoes its 2×n bin matrix.
- If a plot block uses `hold("on")`, close it with `hold("off")` at the end. Lingering `hold("on")` state leaks into the next notebook in directory mode and inflates the captured-plot count.
- Use `<!-- hide -->` before setup-only code blocks the reader doesn't need to see.
- Use template interpolation `${expr}` to embed computed values in prose (e.g. `${mean(v):%.3f}`).
- Comments in notebook code blocks: `%`. Comments in `.rlab` files: `#`.

**Math escaping for GitHub + Obsidian compatibility** (full reference in `../rustlab/docs/notebooks.md`):

- `${expr}$` in plain text auto-wraps as `$<value>$` (math-wrap shorthand). Inside an open `$...$` span, write `$X = ${expr}$` — the value emits bare and the trailing `$` closes the span.
- **In tables, use `\lvert ... \rvert`** (not raw `|...|`) for cardinality / absolute value. Raw `|` inside `$...$` splits the table cell on GitHub. Same for `\lVert ... \rVert` for norms.
- `\$` is the literal-`$` escape (currency). It does not toggle the math tracker, so `\$5 plus ${tax}$` works.
- `$$display$$` math should sit on its own paragraph line.

**Obsidian-aligned markdown features** (render natively on GitHub *and* Obsidian — full reference in `../rustlab/docs/notebooks.md`):

- **Callouts** — prefer `> [!NOTE]` / `[!TIP]` / `[!IMPORTANT]` / `[!WARNING]` / `[!CAUTION]` blockquote syntax. Optional inline title: `> [!TIP] Heads up`. The legacy `<!-- note -->` form still parses; on the next `make notebooks` it auto-migrates to GFM-native syntax in the rendered output.
- **Footnotes** — `[^id]` inline reference, `[^id]: text` definition.
- **Task lists** — `- [ ]` and `- [x]` render as checkboxes.
- **Explicit heading IDs** — `## Section {#stable-anchor}` pins a cross-notebook anchor.
- **Wikilinks** — `[[02-probability-and-softmax]]`, `[[02-probability-and-softmax|softmax lesson]]`, `[[02-probability-and-softmax#Temperature Scaling]]`. The renderer transforms them to ordinary markdown links (target gets `.md` appended for notebook refs); GitHub and Obsidian both render the result natively.
- **Embeds** — `![[diagram.svg]]`, `![[chart.png|alt text]]` for inline images. Path passes through as-is.

**Style:**

- Derive equations step-by-step; never skip a step without explanation.
- Name every variable and state units explicitly.
- Connect math to intuition: explain *why* the result looks the way it does.
- Call out common misconceptions explicitly.

---

## Engineering Lenses (the course's organising device, Phases 12–15)

The course teaches LLM design from **signals and systems**, **modern control / dynamical systems**, and **information theory**. Every lesson 01–26 therefore closes its concept content with one fixed H2, placed before `## Key Takeaways`:

```
## Engineering Lenses
### Signals
### Systems
### Information
```

Rules:

- **Each H3 answers a fixed question.** *Signals*: what is the signal (its axis, units, scale) and what operation acts on it (filter, transform, modulation, normalisation) — with a frequency-domain view when that is meaningful. *Systems*: what is the state, what is the update law, is it stable and what sets its time constant or damping, where is the feedback. *Information*: what bits are created, moved, or destroyed here; what is the floor, bound, or budget — **computed on the lesson's own data**.
- **Every claim opens with a bold honesty label**: `**Exact.**` (a formal equivalence), `**Model.**` (a faithful simplification), or `**Analogy.**` (intuition only, not an identity). Never let an analogy read as an identity.
- **Every H3 that is present contains at least one executed rustlab block** (a computation or a figure). Prose-only lenses are not allowed. A lens with nothing exact or model-grade to say is omitted, and the H2 carries one sentence saying so (e.g. "No signals reading adds to this lesson.").
- The former `## Connection to Information Theory` sections migrate into `### Information`, converted from assertion to computation.
- **Budget:** the lenses add at most one H2 per lesson (typically 40–120 lines); anything larger becomes an exercise or a forward reference. A rewritten lesson should not grow by more than about 40 % in lines.
- **Figures:** under every figure, one `> [!TIP]` line saying what to look for. Side-by-side panels use `subplot` in one block (one captured plot per block). Signed data is plotted signed.
- **Diagrams:** architectural lessons carry a ```` ```mermaid ```` signal-flow / block diagram with tensor shapes on the edges. Use `flowchart LR` or `TD`, short node labels, and quote any label containing parentheses, `|`, or `#` (`A["H (T × d)"]`). The markdown renderer passes the fence through to GitHub; the HTML renderer draws it offline.
- **Demonstrations must demonstrate:** a hand-built "interpretable" matrix is printed and the prose names the entry that proves the claim; a figure described in prose exists in the notebook.
- **Shared helpers:** `lib/info.rlab` (`entropy_bits`, `entropy_nats`, `cross_entropy_bits`, `kl_bits`, `row_entropies_bits`, `ppl_from_nats`) — include with the hidden `run "../lib/info.rlab"` block once the concept has been derived in that lesson (Lesson 02 derives entropy inline first).

### Notation (fixed in Lesson 00 — every lesson follows it)

| Symbol | Meaning |
|---|---|
| $T$ | sequence length; tokens index discrete time $t = 1, \dots, T$ and are the **rows** of every token matrix |
| $d$, $d_{\text{model}}$, $d_k$, $d_{\text{ff}}$ | feature widths; features are the **columns** (channels) |
| $\mathbf{X}, \mathbf{H} \in \mathbb{R}^{T \times d}$ | token / residual-stream matrix; row $t$ is token $t$; layers act by right-multiplication $\mathbf{X}\mathbf{W}$ with $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ — math and code agree |
| $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O, \mathbf{W}_1, \mathbf{W}_2, \mathbf{W}_U, \mathbf{E}$ | learned projections, FFN weights, LM head, embedding |
| $\mathbf{A}$ | attention / mixing matrix: rows = query time $t$, columns = key time $i \le t$ (Lesson 07's uniform version is the special case $\mathbf{A} = \mathbf{W}_{\text{avg}}$) |
| $\tau$ | softmax temperature — never $T$ |
| $\mathbf{P}$ | bigram transition matrix (row-stochastic); $\boldsymbol{\Pi}$ a permutation matrix |
| $\mathcal{L}$ | loss, computed in **nats** in code; prose may report **bits** ($\div \ln 2$) when labelled; perplexity $= e^{\mathcal{L}_{\text{nats}}} = 2^{\mathcal{L}_{\text{bits}}}$ — state the base once per lesson |
| $\bar{\mathbf{x}} = \partial \mathcal{L} / \partial \mathbf{x}$ | adjoint (= the costate $\boldsymbol{\lambda}$ of optimal control; Lesson 15 says so once) |
| $\eta$, $\beta_1$, $\beta_2$, $\mu$ | learning rate, Adam moment decays, heavy-ball momentum |
| indices | 1-based in prose, tables, and code; categorical plot axes carry 1-based labels |

### Exercise solutions

Exercises stay plain numbered lists. For derivation-type exercises only, a hand-written HTML block follows the item (GitHub renders it collapsed):

```
<details><summary>Solution</summary>

…markdown…

</details>
```

Do not use the `<!-- solution -->` directive — it is broken in markdown output (rustlab roadmap A9).

---

## Script Conventions (`.rlab` files)

**Required header block:**
```r
# Script:  [filename].rlab
# System:  [what system is being modeled]
# Concept: [the single concept this script demonstrates]
# Equations: [key equations, in plain text]
# Units:   [what units are used for each quantity]
```

**Rules:**
- Separate logical sections with `# === Section Name ===`
- Plot output saves next to the script: `savefig("foo.svg")` (no `outputs/` prefix). The artefact is gitignored.
- Always `print()` key numerical results a student should verify by hand
- Name files descriptively: `gradient_descent.rlab`, not `script1.rlab`
- Keep scripts short enough to read in one sitting (split if over ~60 lines)
- Scripts under `tutorial/` follow every rule above (header block, `# ===` sections, printed results, library via quoted `run`) but **may exceed 60 lines**: each is a complete program (data → model → loop → curves → sample) rather than one concept, and splitting it would hide the pipeline the tutorial exists to show
- Each script must run independently given `lib/`: shared code is pulled in with `run "../../lib/<name>.rlab"` (quoted, script-relative path) at the top of the script; never copy a function between scripts

---

## Rustlab Language Reference

Rustlab is a scientific computing CLI (`../rustlab`) with a MATLAB-like scripting language. Full reference: `../rustlab/docs/quickref.md`. Function signatures and examples: `../rustlab/docs/functions.md`. Notebook spec: `../rustlab/docs/notebooks.md`.

### Language Essentials

- 1-based indexing: `v(1)` is the first element; `v(end)` is the last
- Suppress output with `;`; comment with `#` or `%`
- Element-wise ops: `.^`, `.*`, `./`; matrix multiply: `*`; conjugate transpose: `'`
- Column vector: `v = [a; b; c]`; matrix: `M = [a, b; c, d]`
- Range: `1:10`, `0:0.1:1`, `10:-1:1`
- For loop: `for i = 1:n` ... `end`
- While loop: `while cond` ... `end`
- Conditionals: `if` / `elseif` / `else` / `end`
- Switch: `switch expr` / `case val` / `otherwise` / `end`
- Functions: `function [out] = name(args)` ... `end`
- Anonymous functions: `@(x) x.^2`; function handles: `@name`
- Chain indexing: `f(args)(i)` works without a temporary
- Compound assignment: `+=`, `-=`, `*=`, `/=`
- Line continuation: `...`
- Destructuring: `[X, Y] = meshgrid(x, y)`
- Indexed assignment grows vectors: `v(i) = val`
- String arrays: `{"a", "b", "c"}`
- Structs: `s.field = val` auto-creates struct
- `clear` removes all variables; `clf` clears current figure
- Include another file: `run "path.rlab"` (quote the path — an unquoted leading `..` fails to lex); resolves relative to the calling script, or to the notebook for notebook blocks

### Function Reference (subset relevant to this tutorial)

**Math (element-wise):** `exp`, `log`, `log2`, `log10`, `sqrt`, `abs`, `sin`, `cos`, `asin`, `acos`, `atan`, `atan2`, `tanh`, `sinh`, `cosh`, `real`, `imag`, `conj`, `angle`, `floor`, `ceil`, `round`, `mod`, `sign`

**Statistics:** `sum`, `prod`, `cumsum`, `min`, `max`, `argmin`, `argmax`, `mean`, `median`, `std`, `sort`, `trapz`, `hist(v,n)`, `all`, `any`

**ML / Activations:** `softmax(v)` / `softmax(M)` (row-wise, 0.3.3+), `relu(v)`, `gelu(v)`, `gelu_grad(v)` (0.3.10+), `layernorm(v)` / `layernorm(M)` (row-wise) / `layernorm(v, eps)`

**Array construction:** `zeros(n)` / `ones(n)` / `rand(n)` / `randn(n)` / `randi(imax, n)` are **n×n** (rustlab 0.3.26, MATLAB). A row is `zeros(1, n)`, `ones(1, n)`, `rand(1, n)`, `randn(1, n)`, `randi(imax, 1, n)`; a column is `zeros(n, 1)`. `zeros(m, n)` is m×n. `zeros(1, n)` is a 1×n matrix, not a bare vector; `length` of it is `n` (`max(size)`). `rand()` and `randi(imax)` stay scalars. `eye(n)`, `linspace(a,b,n)`, `logspace(a,b,n)`.

**Array inspection:** `len(v)`, `length(v)`, `numel(x)`, `size(x)`

**Matrix ops:** `reshape(A,m,n)`, `repmat(A,m,n)`, `transpose(A)`, `diag(v)` / `diag(M)`, `outer(a,b)`, `kron(A,B)`, `inv(M)`, `linsolve(A,b)`, `det(M)`, `trace(M)`, `rank(M)`, `eig(M)`, `svd(A)`, `expm(M)`, `norm(v)` (vector 2-norm) / `norm(M)` (matrix 2-norm, largest singular value, since 0.3.40) / `norm(M, "fro")` (Frobenius) / `norm(M, p)`, `dot(u,v)`, `cross(u,v)`, `meshgrid(x,y)`, `roots(p)`

**Concatenation:** `horzcat(A,B,...)` / `[A, B]`, `vertcat(A,B,...)` / `[A; B]`

**Structs:** `struct("k",v,...)`, `s.field`, `s.field = val`, `isstruct(x)`, `fieldnames(s)`, `isfield(s,"name")`, `rmfield(s,"name")`

**String arrays:** `{"a","b","c"}`, `sa(i)`, `iscell(x)`, `length(sa)`, `numel(sa)`

**Higher-order:** `arrayfun(f, v)`, `feval("name", args...)`, `parmap(f, indices)` (scalar / vector / matrix-returning lambdas; 0.3.3+), `parsum(f, xs)` / `parmap(f, xs, "sum")` (parallel tree-order sum without packing results; 0.3.96+)

**I/O:** `print(x,...)`, `disp(x)`, `fprintf(fmt,...)`, `sprintf(fmt,...)`, `commas(x)`, `save(file,x)`, `save(file,"name",x,...)` (NPZ), `load(file)`, `load(file,"name")`, `whos`

**Plotting (primary API — interactive plot + file save):**
```
plot(v)  /  plot(x, y, "color", "blue", "label", "name", "style", "dashed")
bar(y)  /  bar(labels, y)  /  bar(M)        — bar / categorical / grouped
scatter(x, y)
imagesc(M, "viridis")                        — heatmap (colormaps: viridis, jet, hot, gray)
heatmap(M)  /  heatmap(M, "title")           — heatmap with numeric axes
heatmap(xlabels, ylabels, M [, "title" [, "viridis"]])  — heatmap with categorical axis labels (row 0 at top)
[X, Y] = meshgrid(x, y)                      — coordinate matrices (size length(y) × length(x))
surf(Z)  /  surf(X, Y, Z)  /  surf(X, Y, Z, "viridis")  — 3D surface (rotatable HTML, static SVG/PNG)
histogram(v)
savefig("file.svg")                          — save current figure to SVG, PNG, or HTML
```

Use `heatmap(xlabels, ylabels, M, ...)` instead of `imagesc(M, ...)` whenever the matrix has categorical row/column meanings (vocabulary tokens, token positions, head/dim names) — the labels turn the heatmap into a direct lookup. Reach for `imagesc` for purely numeric matrices (loss landscapes, positional-encoding `pos × dim`, hidden activations).

**Figure controls:**
```
figure()  /  figure("file.html")
subplot(rows, cols, idx)
hold("on")  /  hold("off")
grid("on")  /  grid("off")
title("text")  /  xlabel("text")  /  ylabel("text")
xlim([lo, hi])  /  ylim([lo, hi])
hline(y, "color", "label")                   — horizontal reference line
legend("s1", "s2")
clf                                          — clear current figure
```

**Canonical save pattern.** The shorthand `savebar`, `savescatter`, `saveimagesc`, and `savehist` wrappers are deprecated — use the `plot/bar/scatter/imagesc` call followed by `savefig(file)`. Note the semicolon on `figure();` (see the authoring rules — bare `figure()` echoes its handle):

```
figure();
bar(y, "title")                    % or: scatter(x, y, "title")
savefig("outputs/chart.svg")

figure();
imagesc(M, "viridis")
title("Heatmap")
savefig("outputs/heatmap.svg")
```

**Multi-panel heatmaps and signed data (fixed in 0.3.7):** `subplot` + `heatmap`/`imagesc` SVG export renders every panel, and heatmaps colour by signed value. The 0.3.6-era split figures and non-negative shifts were removed in Phase 11; do not reintroduce them.

---

## Rustlab Recommendations

This section is the running record of rustlab feature requests, breaking changes, and idiomatic patterns the curriculum has had to adapt to. A standalone, upstream-facing bug report from the 2026-07-12 full-curriculum audit (repros, impact, suggested fixes) lives at `docs/rustlab-issues-2026-07-12.md`. Three groups, ordered for triage:

1. **Open feature requests** — wanted but not yet landed.
2. **Required idioms / breaking changes** — current rules new code MUST follow.
3. **Landed (✅)** — historical record, most-recent rustlab version first.

**Performance requests go through the flywheel, not this list.** Speed work on rustlab is driven by `perf/` and the protocol in `docs/perf-flywheel.md`: `make perf LABEL=…` measures the Sherlock training workload and checks correctness, `perf/iterations/NN-requests.md` holds each round of at most four ranked requests with acceptance targets on benchmark keys, and rustlab answers with a binary and a response note. Rules for agents: (1) never edit `../rustlab`; hand over the request file instead. (2) Every request cites a key from `perf/bench_suite.rlab` and a target value. (3) A speedup counts only if `make perf-gate` passes. (4) When rustlab adds a builtin the library can use, adopt it in `lib/gpt.rlab`, run `make sherlock-test`, and record a separate `iterNNb` run. (5) Append to `perf/history/` and `perf/reports/`; never rewrite them. (6) Update the "Current state" table in `docs/perf-flywheel.md` at the end of every turn. Functional gaps that are not about speed still belong in the list below.

When a needed function is missing from rustlab, record it here with the format:

```
### function_name(args) -> return_type
**Needed for:** Lesson NN — [title]
**Purpose:** [what it computes]
**Example:** result = function_name(arg1, arg2)
```

---

## Open feature requests

### Automatic differentiation — `grad(f, x)` or a reverse-mode tape
**Needed for:** Lessons 15, 22, 24 — backpropagation, the capstone training loop, and full-backprop fine-tuning (SFT/DPO).
**Purpose:** Compute gradients of a scalar loss w.r.t. parameter matrices without hand-deriving and hand-coding every backward op. Today the curriculum derives the chain rule analytically and codes each backward pass by hand (`backward`, `layernorm_bwd`, `gelu_grad`, …). This is pedagogically valuable once (Lesson 15/24) but forces every training script to carry a bespoke, error-prone backward path.
**Current state (0.3.6):** Only numeric grid gradients exist — `gradient` (2-D scalar field) and `gradient3` (3-D). There is no autodiff over the expression graph.
**Example (target):** `[dW, db] = grad(@() loss(W, b, batch), {W, b});`

### Struct-field indexing — `s.M(t, :)`
**Needed for:** Lessons 22, 24 — every backward-pass function.
**Purpose:** Index a matrix stored in a struct field directly. Today `acts.M(t, :)` parses as a call to a function `M(...)`, so each backward function unpacks ~18 cache fields into locals (~20 boilerplate lines × 5 scripts).
**Current state (0.3.7):** Still not supported (`s.M(2, :)` → `undefined function 'M'`); also cannot destructure into fields (`[P.E, M.E] = f(...)`). `lib/transformer.rlab` unpacks cache/parameter fields to locals and uses temporaries in `adamw_step`.
**Example (target):** `Q_row = cache.Q(t, :);`

### Lint for scalar linear-indexing of matrices — `M(i)` where a row was meant
**Needed for:** the whole curriculum. The 2026-07-12 audit found **eight** latent instances of the pre-0.3.0 row idiom (lessons 04, 05 ×3, 07 ×2 + script, 08, 10, 15), several published with visibly-broken output (NaN probability matrices, a backward pass failing its own finite-difference check). This is the single most damaging bug class the curriculum has hit.
**Purpose:** `rustlab run --lint` (or a default stderr note) flagging scalar linear reads of true matrices, especially `sum(M(i))` / `p = P(i)` patterns inside loops over rows.

### Integer `size()` display
**Purpose:** `print(size(X))` renders `[1×2] 8.000000 64.000000` for what is conceptually `[8, 64]`. (The single-output `svd` half of this request landed in 0.3.7.)

### `A^k` on a square matrix is element-wise
**Needed for:** the Phase 13 controls lessons (powers of `I − ηH`, Markov-chain `P^t`).
**Current state (0.3.7):** `[0,1;-1,-0.5]^2 ≠ A*A` — silent wrong answers (rustlab roadmap A8). Write `A*A`, a loop, or `expm`.

### `<!-- solution -->` directive breaks markdown output
**Current state (0.3.7):** emits an unclosed and duplicated `<details>` in `-f markdown` (rustlab roadmap A9). Exercises stay plain numbered lists; use hand-written `<details><summary>` HTML only for derivation-type solutions until fixed.

### Plotting and language quirks found during the 2026-09-27 rewrite (0.3.7)
- `hline`/`yline` called after `plot`/`bar`/`semilogy` **replaces** the series unless `hold("on")` is active — always `hold("on")` before adding reference lines (this had blanked `gqa.rlab`'s curve).
- The SVG backend drops `plot`/`scatter` series overlaid on `contour`/`contourf`/`imagesc` (all call orders); draw level sets as `plot` lines or use two figures.
- `quiver` needs gridded origins and rescales shaft lengths to the grid; one or two arrows at a point render wrong. Arrows are drawn as short `plot` polylines.
- `hold("on")` must be re-issued after each `subplot(...)`.
- `svd` has an absolute floor ≈ 1e-8 (`svd(diag([1, 1e-9, 1e-12]))` → `[1, 0, 0]`); do not report σ_min below it.
- Until 0.3.75, `V(:, i)'` did not transpose a column slice (it stayed a vector). From 0.3.75 a single column `M(:, k)` is an N×1 column and `M(:, k)'` is a 1×N row. `diag(D)` returns a row.
- Indexed compound assignment `C(i, j) += 1` does not parse — write it out.
- Integer-class matrix `*` is element-wise (`int32(A) * int32(B)` = `A .* B`).
- `snr` and `histogram` reject 1×n matrices — pass `randn(n)` vectors or `reshape`.
- `print` accepts at most 16 arguments; there is no `vline` (draw a two-point series).
- Template interpolation: `${expr}` immediately followed by `\times$` or `> 1$`, and the `$${expr}$$` form, are not expanded — put a space or reword.
- Wikilinks inside `> [!NOTE]`/`[!TIP]` callouts are **not** transformed by the markdown renderer — use plain `[text](NN-slug.md)` links there.

### `run` path handling
**Current state (0.3.7):** an unquoted `run ../x.rlab` fails to lex (`invalid number: ..`); the quoted form works. A `run` nested inside a script that a notebook runs resolves relative to the notebook directory, not the script. Both are worked around by convention (quoted paths; notebooks never `run` lesson scripts).

### Markdown render captures one plot per code block
**Current state (0.3.7):** a block with several `figure()` calls emits one SVG in `-f markdown`; `<!-- grid: N -->` is HTML-only. Side-by-side panels use `subplot`.

### Training-workflow performance and text I/O (Sherlock tutorial, 0.3.9, 2026-10-18)
**Needed for:** `tutorial/sherlock/` — corpus-scale training, SFT, distillation and generation.
**Measured:** 811 k-parameter character GPT, `T = 128`: forward 48 ms, backward 99 ms per window; 814 tok/s serial, 4,106 tok/s inside `parmap(8)`, 2,527 tok/s for the whole training step; bare matmul 8.0–8.2 GFLOP/s because storage is `Complex<f64>` and `*` is ndarray's `zgemm` with no BLAS linked. Full tables, breakdown and cost model: `docs/sherlock-performance-and-rustlab-requests.md`.
**Requests, ranked by measured impact:** (1) real-valued BLAS `dgemm` behind `*` (optionally `single`) — matmul share ÷5–30, a training window 2–3× faster today and ≈ 7× with the interpreter overhead also addressed; (2) `pagemtimes` / threads inside `*` — recovers the `parmap` efficiency loss (5.2× on 14 cores) and collapses the per-head loops; (3) text I/O and string ↔ code conversion (`fileread`, `double(str)`, `char(codes)`, `\n` / `\"` escapes in literals, `sa(i) = "x"` into a string array) — removes `prepare_corpus.py`; (4) fused causal `attention(Q, K, V, "causal")` with a backward; (5) reverse-mode autodiff (deletes ≈ 150 of the 460 lines of `lib/gpt.rlab`); (6) in-place `M(r, :) += X` / `s.f += X`; (7) `rustlab run` script arguments (`make sherlock-ask` writes `question.rlab` because there is no `argv`); (8) `--profile` attribution for nested user functions and operators (today `gpt_forward` / `gpt_backward` never appear).
**Quirks hit (each reproduced):** `"\n"` in a plain literal is two characters and `"\""` terminates the literal (use `sprintf("%c", 10)` / `sprintf("%c", 34)`); a string-array element cannot be assigned by index (build the array in one `{…}`); `reshape(v, n, 1)` of a vector collapses to a bare vector so `repmat(v, 1, d)` tiles sideways (use `outer`); user functions cannot read script variables (pass everything as arguments); `sprintf("%d", true)` errors (`expected scalar, got bool`); a one-line `for i = 1:3 y = y + i; end` is a parse error; `strcat`, `unique`, `char`, `upper`, `fileread` are undefined (`+` concatenates strings); `s.a += 1` and `M(r, :) += X` are parse errors; `save` does not create directories and there is no `mkdir` / `exist` / `isfile` (the `make` targets create the checkpoint directories). Found while building the perf harness (2026-10-18, 0.3.9): the profiler recorded only outermost user functions, in-script `profile()` printed no exit report, and `parmap` copied the caller's environment per task. All three are fixed in 0.3.10. Still true: `clear x` is a parse error, and there is no `fopen` (the harness prints `PERF`/`GATE` lines and Python stores them).

### ~~Module / import system~~ — ✅ resolved by `run` (0.3.7, verified 2026-09-27)
`run "file.rlab"` merges a file's functions and variables into the caller's scope, from scripts and from notebook blocks (with `rustlab.toml` `[notebook] jail_root = "."`, or `--jail-root` to override). `lib/transformer.rlab`, `lib/sampling.rlab`, `lib/bigram_lm.rlab` replaced ≈ 700 duplicated lines in Phase 11.

### ~~Warning on non-finite / degenerate plot data~~ — ✅ landed in 0.3.7
### ~~MATLAB-convention single-output `svd`~~ — ✅ landed in 0.3.7
### ~~CLI should announce itself as the `.rlab` handler~~ — ✅ landed in 0.3.6

---

## Required idioms (breaking changes and rules)

### ~~`cache` is a reserved word~~ — ✅ fixed in 0.3.7 (soft keyword)
The 0.3.6 `cache` statement had reserved the lowercase identifier; 0.3.7 made it a soft keyword. `lib/transformer.rlab` uses `cache` for the activation cache again; the `acts` rename and its `# TODO` markers were removed in Phase 11.

### ⚠️ Same-version behaviour drift: the 2026-07-11 binary still reports 0.3.6
The July rebuild changed observable behaviour without a version bump: the `cache` reservation above, floating-point last-digit changes in reductions, and heatmap NaN handling (NaN cells now gray, colorbar excludes non-finite). `make notebooks-check` diffs against books rendered by the June build will show those deltas. When the drift guard fires with no source change, suspect a binary update — check the binary's mtime — and re-render. Details: `docs/rustlab-issues-2026-07-12.md` §5.

### ⚠️ BREAKING (rustlab 0.3.26): `zeros(n)` / `ones(n)` / `rand(n)` / `randn(n)` / `randi(imax, n)` are n×n
A single size used to allocate a length-n vector. It now allocates an n×n matrix (MATLAB). A length-n row is `zeros(1, n)`, `randn(1, n)`, `randi(imax, 1, n)`; a column is `zeros(n, 1)`. `rand()` and `randi(imax)` stay scalars. `zeros(1, n)` is a 1×n matrix, not a bare vector; `length` is `max(size)`, so `length(zeros(1, n))` is still `n`, and `sort` / `cumsum` / `diag` / `outer` treat a 1×n or n×1 as a vector. New code that wants a sequence must pass the row count. In 0.3.26–0.3.43 a 1×n matrix was not a subscript (`invalid index type: matrix`). From 0.3.44 a 1×n or n×1 index is accepted again, and a 1×1 matrix is accepted where a scalar is. The curriculum still writes `ids(:)` and `sum(q .* k)` (a scalar dot product). From 0.3.75 `x(:)` and `reshape(x, N, 1)` are N×1 columns, and a single column `M(:, k)` is N×1; a row subscript of that column still gathers rows. A left-multiply treats that column as N×1, so a stationary row is `reshape(V(:, k), 1, n)`. The legacy row write `M(t) = row` accepts a vector and rejects a 1×n matrix; write `M(t, :) = row`.

### ⚠️ BREAKING (rustlab 0.3.56): array comparisons are logical, not 0/1 doubles
`class([1, 2] > 0)` is `"logical"`. From 0.3.67, numeric builtins and the plot functions (`mean`, `reshape`, `heatmap`, and the rest of that list) accept a logical array as 0/1 and return a double, except the shape functions (`reshape`, `repmat`, `transpose`, `diag`, `sort`, `min` / `max`, `cat`), which stay logical when every input is logical. `sum(mask)` counts the trues. `double` of a 1×n logical is a 1×n matrix (it was a vector in 0.3.56–0.3.66). `parmap` does not pack a logical array returned from a worker. The lessons pass a comparison straight to `mean`, `reshape`, and `heatmap`.

### ⚠️ BREAKING (rustlab 0.3.40): `norm(M)` is the matrix 2-norm
With no second argument, `norm` of a matrix is the largest singular value, the same number as `norm(M, 2)`. It used to be Frobenius. A vector is unchanged (and a 1×n or n×1 matrix matches that Euclidean length). The entrywise magnitude the lessons compare with $\sqrt{Td}$ is `norm(M, "fro")`.

### ⚠️ BREAKING (rustlab 0.3.21): `eig` order and eigenvector signs
Eigenvalues of a real symmetric or Hermitian matrix come back in ascending order. General (non-symmetric) eigenvalues, and `roots`, can also change order. Eigenvector signs are not stable across versions: compare `A*V - V*D`, or pick a column with `argmax` / `argmin` on the eigenvalues, rather than indexing `V(:, 1)` or `lam(1)` for a particular mode.

### ⚠️ BREAKING (rustlab 0.3.0): `M(scalar)` is now a linear-index element, not a row
**Hit during the 0.3.0 audit.** Previously `M(2)` returned the second *row* of a matrix; in 0.3.0 it returns the second column-major *linear element* (matches `find(M)`'s 1-based linear indices and is consistent with vector indexing).
**Migration recipe:** anywhere a script meant "row `t` of M", rewrite as `M(t, :)`. The notebooks and scripts in this repo were swept after the 0.3.0 release — but the sweep was incomplete: the 2026-07-12 audit found and fixed eight more latent instances (lessons 04, 05, 07, 08, 10, 15), several of which had shipped visibly-broken rendered output. Treat any remaining `sum(M(i))` / `p = P(i)` inside a row loop as a bug until proven otherwise. The canonical idioms are:
- Row read: `S(t, :)`, `E(curr, :)`, `H(t, :)`, etc.
- Element read: `M(t)` returns a scalar.
- Row write: rustlab 0.3.4 added the symmetric `M(t, :) = vec` form; new code should prefer it. The legacy `M(t) = vec` (assign linear-index starting at `t * nrows`, which lines up with row `t` when the RHS is a row vector) still works and is bit-identical, so existing scripts have been left as-is to avoid churn.

### `softmax(logits(1))` after a vector × matrix
**Hit while writing:** Lessons 18 and (preventatively) 16, 17.
**Symptom:** The idiom `logits = h * W; p = softmax(logits(1))` mis-fires when `h` is a vector — `h * W` returns a *vector*, so `logits(1)` extracts the first scalar element. Softmax of a scalar yields a 1×1 matrix that breaks downstream `p(j)` indexing.
**Workaround in use:** Call `softmax(h * W)` directly. The vector-valued result indexes correctly with `p(j)`. If a 1×N matrix really is needed, write `reshape(h * W, 1, vocab)`.

### ⛔ `break` / `continue` — **declined upstream**; use `while ... && cond` instead
**Status:** The rustlab project has declined to add `break` / `continue` keywords. The canonical idiom for early-exit in this curriculum is a `while` loop whose condition encodes "keep going until the hit", relying on short-circuit `&&` (rustlab 0.3.0+) to guard the bound check.
**Required pattern** for "find the first index that satisfies a predicate":
```
% Walk forward to the first index whose cumulative mass clears P.
j = 1;
while j < K && c(j) < P
  j = j + 1;
end
n_keep = j;
```
**Required pattern** for inverse-CDF sampling (was `for ... return;`):
```
% Walk the cumulative distribution until we cross r.
c = cumsum(p);
r = rand();                      % rustlab 0.3.4+
N = length(p);
i = 1;
while i < N && c(i) < r
  i = i + 1;
end
tok = i;
```
**Do not use** any of these older workarounds in new code:
- `break;` (errors with `undefined variable 'break'`)
- `continue;` (same)
- The `found = 0/1` flag inside a `for` loop
- `return;` from a `for` loop as a mid-loop exit

All currently-committed scripts and notebooks use the `while` form; new lessons should follow suit.

### Scalar-indexing pitfall: `length(scalar)` works, but `scalar(j)` does not
**Symptom:** `x = 5; x(1)` errors with `undefined function 'x'` even though `length(5)` returns 1.
**Rule:** Wrap a scalar in `[id]` (a 1×1 matrix) at any point where downstream code will index into the result with `value(j)`. Concretely, the capstone's `expand_token` returns `[id]` for the terminal base case so that `char_names(chars_i(j))` works in the caller.
**Use the bare scalar** when the consumer is `length(.)`, arithmetic (`x + y`), or concatenation (`[x, y]`).

---

## Landed ✅

Resolved feature requests and fixed bugs, most-recent rustlab version first.

### rustlab 0.3.81–0.3.108 (verified 2026-12-04; source `bf4a4c7`, tag `v0.3.108`)

`length([])` is 0 (0.3.81; was `max(size)` on a 1×0 empty). `[notebook] jail_root` in `rustlab.toml` (0.3.99) replaces the Makefile `--jail-root .`. Lesson wikilink titles show in HTML (0.3.99); markdown output still uses slugs. `parsum` / `parmap(..., "sum")` (0.3.96) adopted in Sherlock train/distill and the perf e2e key; SFT keeps `parmap` for per-row QA/replay losses. Softmax small-array speedup (0.3.97 / R3) measured on a 4-vCPU x86 Xeon VM: `prim.softmax_129x129` 53 µs, `prim.attn_head_129x32` 103 µs. `input(prompt, "s")` drives `tutorial/sherlock/chat.rlab` (0.3.104). Gate PASS at 1.42e-15; `make sherlock-quick` 36,068 tok/s on that VM. R1/R2 and the M4 acceptance numbers for R3 remain open.

### rustlab 0.3.67–0.3.80 (verified 2026-11-22; source `c9bfd244`, version 0.3.80)

0.3.67 accepts a logical array in `mean`, `reshape`, `heatmap`, and the other numeric builtins (shape functions stay logical). `double` of a 1×n logical is a 1×n matrix. 0.3.75 makes `x(:)`, `reshape(x, N, 1)`, and a single column `M(:, k)` an N×1 column, and `M(:, k)'` a row. 0.3.68 draws plot text with a bundled font, so a Linux build needs only a C compiler and libc headers. The lessons pass comparisons to `mean` / `reshape` / `heatmap` directly, and Lesson 05 reshapes the stationary eigenvector to a row.

### rustlab 0.3.64 (verified 2026-11-12; source `1c45aa6`)

Every lesson and the Sherlock tutorial run (`make notebooks`, `test_gpt_lib.rlab`, `make sherlock`), and the perf gate passes at 1.42e-15. The `run "../../lib/…"` bug from 0.3.14–0.3.16 is fixed (`doctor_probe.rlab` passes). Matrix multiply reaches 130–384 GFLOP/s, and the training step is 36,050 tok/s (perf run 10, past the PyTorch `float64` goal). Since 0.3.56 a comparison returns a logical array. Until 0.3.67 `reshape` rejected it, so `lib/gpt.rlab` wrapped the `gpt_dlogits` mask in `double()`. That wrapper is gone on 0.3.67 and later.

### rustlab 0.3.12–0.3.16 (checked 2026-10-23; 0.3.16 built from an uncommitted `feature/notebook-diff-words` checkout)

There are no performance changes for this repo: the training step is the same as 0.3.11 within 1 % side by side. 0.3.13 prints integer arrays as integers, so Lesson 26 now shows `q(1, 1:6) = [1×6] (int8) 35 36 …` instead of `35.000000 …` (re-rendered). 0.3.14 binds `ans` for printed top-level expressions. **Broken in 0.3.14–0.3.16:** `run` changes into the script's folder and then reopens the relative path from there, so `run "../../lib/<name>.rlab"` fails ("No such file or directory"). This breaks 45 lesson scripts (`make lesson-02`) and every `tutorial/sherlock/*.rlab`. A single `../` still works by coincidence, and the book renders, because the notebook jail skips the directory change. Reported to rustlab in `perf/iterations/03-requests.md`. Until it is fixed, run the scripts with 0.3.11–0.3.13.

### rustlab 0.3.11 (verified 2026-10-20; installed from `../rustlab` main @ `09cf101`, release `78b6c49`, rustlab PR #79)

This release answers perf flywheel iteration 02; see `perf/iterations/02-requests.md` and its outcome table. Arrays are copy-on-write, so reading a variable, passing an argument or a struct, a lambda capture and a `parmap` task all share the buffer. `reshape` is one tiled transpose, and none when the order is unchanged. A one-row `[…]` fills one preallocated buffer. Products with a transposed operand (`A' * B`, `A * B'`) pass views to the multiply, so `--profile=ops` shows no `[transpose]` rows. Region writes copy whole row segments. The variable table uses a fast hash. Scalar-function builtins (`tanh`, `exp`, `gelu`, …) run in parallel from 16,384 elements. Training step 9,967 → 17,470–19,310 tok/s. **Behavior changes:** array division by a real number divides each part, so `x ./ y` equals scalar `x / y` bit for bit. Book pages moved in their last digits, and the gate trajectory by 2.0e-16. Negating a real value no longer leaves a `-0` imaginary part, and `save` keeps every nonzero imaginary part. **Still true:** implicit expansion works (`X .* row`, `X - col`, where `col` is `T × 1`), but it is slower than `outer` plus a same-shape operation, so the library keeps `gpt_rows` / `gpt_cols`. A column slice `M(r, 1)` is a bare vector, so use `.'` to get a `T × 1`. Linear indexing reads and writes a matrix in column-major order (`P(lin) = P(lin) - 1`). `lib/gpt.rlab` needs 0.3.11 or later.

### rustlab 0.3.10 (verified 2026-10-18; installed from `../rustlab` main @ `1ebb762`, rustlab PR #77)

This release answers perf flywheel iteration 01; see `perf/iterations/01-requests.md` and its outcome table. Real matrix products use `f64` dgemm, 46–56 GFLOP/s against 8.6–8.9 before. The profiler records nested user functions with inclusive and self time, adds `[matmul]` and `parmap:<name>` rows, and `--profile=ops` adds operator and indexing rows. The profile table gained a `Self (ms)` column, and in-script `profile()` now reports at exit. `parmap` workers no longer copy the caller's variables, and struct field reads no longer copy the whole struct. Elementwise operators and indexing borrow their operands, and `sum(M, 1)` adds rows directly. New builtin: `gelu_grad(x)`. **Curriculum impact:** the Sherlock training step is 4.4× faster. `lib/gpt.rlab` calls `gelu_grad`, so it needs 0.3.10 or later. Real matrix products can differ from 0.3.9 in the last digits, so a re-render changed five book pages only there. All 26 lessons' scripts run unchanged.

### rustlab 0.3.7 (verified 2026-09-27; binary built from `../rustlab` main @ `edd2d64`)

**Curriculum impact (Phase 11):** `cache` soft keyword; heatmaps colour by signed value; `subplot` + heatmap SVG exports all panels; bare `figure()`/`histogram()` no longer echo; single-output `svd` returns singular values; `rustlab run` exits 1 on error (so `make lesson-NN` gates CI); stderr warnings for NaN/Inf plot data and unrecognised colours (`"gray"`/hex now accepted); `run "file.rlab"` include (see the module-system entry above); column-range slicing `Q(:, a:b)` and region writes; elementwise two-argument `max`/`min`; `tic`/`toc`; integer types `int8…uint64` and `qfmt`/`quantize`/`snr` (basis for the planned Lesson 26); native complex phasors for RoPE/PE; controls and DSP toolboxes (`eig`, `expm`, `lyap`, `tf`, `bode`, `step`, `freqz`, `fft`) for Phases 12–14; `frame()` + `saveanim("x.gif")` captured into the markdown book; mermaid fences rendered offline and passed through to GitHub. Notebook I/O is jailed to the collection root — widened via `rustlab.toml` `[notebook] jail_root` (0.3.99+; previously Makefile `--jail-root .`). A full re-render under 0.3.7 was byte-identical to the 0.3.6 book except one lesson-04 legend label (labelled-scatter fix).

### rustlab 0.3.6

**`rustlab run` self-identifying banner.** Resolves the long-standing "CLI should announce itself as the `.rlab` handler" feature request. `rustlab run foo.rlab` now emits a one-line stderr banner before execution, e.g. `rustlab 0.3.6 — interpreting foo.rlab (.rlab)`, giving every shell-pasteable command clear provenance (rustlab, not MATLAB). No script or notebook changes needed.

**`imagesc` y-axis orientation now matches MATLAB/Octave.** `imagesc` previously rendered matrix row 1 at the top (image convention) but labelled the y-axis bottom-to-top (physics convention) — the two silently disagreed. 0.3.6 aligns both to MATLAB/Octave exactly: image-convention render **and** reversed y-axis labels (row 0 at the top), default `axis("ij")`. New panel controls `axis("xy")` (row 0 at bottom, for physics/meshgrid plots), `axis("ij")` (default), and process-wide `set_default_axis(...)`. **Impact on this curriculum: none** — a full `make notebooks` re-render under 0.3.6 produced byte-identical plot SVGs (the change affects the interactive/plotters path, not the notebook SVG-export backend). All heatmaps (`imagesc(M, "viridis")` in lessons 05–16) are unaffected. Use `axis("xy")` only if a future lesson needs physics-up orientation. *(Caveat added 2026-07-12: the "byte-identical" claim held for the June 0.3.6 build; the 2026-07-11 rebuild — still reporting 0.3.6 — changed heatmap NaN rendering and reduction FP digits. See the "Same-version behaviour drift" idiom above.)*

**Markdown renderer strips trailing blank lines.** `rustlab-notebook render --format markdown` now collapses blank-line runs and strips trailing blanks. A 0.3.6 re-render removed exactly one trailing blank line from each `book/*.md` file; no other content changed.

**`rustlab notebook` subcommand removed → standalone `rustlab-notebook`.** Notebook rendering now lives entirely in the separate `rustlab-notebook` binary (`rustlab-notebook render notebooks --format markdown ...`). The `Makefile` already invokes `rustlab-notebook` directly, so the `notebooks` / `html` targets are unaffected.

**Persistent function-result cache (`rustlab cache`).** New `rustlab cache status|list|clear|prune` subcommand inspecting an on-disk cache of function results. Optional performance feature; the curriculum does not rely on it.

### rustlab 0.3.4

**`A(i, :) = vec` symmetric row-write.** `A(i, :) = vec` writes a row exactly symmetric to the `A(i, :)` row-read. The older `A(i) = vec` legacy form still works and produces identical results; new code should prefer the symmetric `A(i, :)` form. Existing scripts continue to use the legacy form — bit-identical, left in place to avoid churn. One latent correctness bug was uncovered along the way: Lesson 10's `X_tok(t) = E_pe(ids(t))` had silently broken under the 0.3.0 M(scalar) breaking change (the RHS returns a scalar, not a row); fixed to `X_tok(t, :) = E_pe(ids(t), :)` in 0.3.4.

**`rand()` zero-arg form.** Returns a scalar in `[0, 1)`, matching MATLAB / Octave convention. The `rand(1)(1)` chain-index workaround is no longer needed. Migrated lessons 21 and 22 `sample_categorical` helpers.

**`length(scalar)` returns 1.** A function that may return a scalar OR a vector composes cleanly with `[L, R]` concatenation and with downstream `length()` calls. **However, scalar indexing still errors** — see "Scalar-indexing pitfall" in the Required idioms section above.

**Strided LHS assignment.** `v(1:2:6) = [1, 2, 3]` writes the strided slice in one assignment. The lessons did not previously rely on it (used element-by-element writes); it is now available for future scripts.

### rustlab 0.3.3

**`softmax(M)` row-wise matrix overload.** `softmax(M)` returns a matrix of the same shape with each row softmax-normalised (dim=2, ML convention). One call replaces the `for t = 1:T; A(t) = softmax(S(t, :)); end` idiom. Migrated lessons 21 (`kv_cache.rlab`) and 23 (`gqa.rlab`) — the two scripts written before 0.3.3 that still had the per-row loop. Earlier lessons 08, 13, 14, 15 already used the matrix overload (migrated on the original feature request).

Example: `A = softmax(S_masked);` — per-row softmax on a T × T scores matrix.

**`parmap` with vector/matrix-returning lambdas.** `parmap(f, 1:N)` where `f(i)` returns a $d$-vector produces an $N \times d$ matrix (row-stacked). Every row-/position-/head-parallel transformer pattern is now expressible as a single `parmap` call. The Lesson 20 sidebar's table was updated to reflect the new capability. Pre-existing per-row `for` loops remain pedagogically explicit and were not rewritten.

Examples that now work:
```
A = parmap(@(t) softmax(S(t, :)), 1:T);                   % per-row softmax → T × T
H_out = parmap(@(t) ffn(H(t, :), W1, b1, W2, b2), 1:T);   % per-position FFN → T × d_model
```

### rustlab 0.3.2

**Renderer math-escape regression fixed.** Rustlab 0.3.1's markdown renderer had doubled every backslash spacing command inside LaTeX math (`\;` → `\\;`, `\!` → `\\!`, `\,` → `\\,`, `\|` → `\\|`) and rewrote `^*` → `^{\ast}`. 0.3.2 restored single-backslash output. `make notebooks` now produces bit-identical output to the pre-0.3.1 renders for every unchanged source file. Lessons no longer need to avoid those constructs in math.

### rustlab 0.3.0

**Multi-output function definitions.** `function [dE, dW, L] = step_grad(...)` with `[dE, dW, L] = step_grad(curr, nxt, E, W)` at the call site. The struct-return workaround is no longer needed; lessons 18 and 20 have been migrated to the native multi-output form.

**Logical `&&` and `||` short-circuit.** `if i < L && seq(i + 1) == val` evaluates LHS first and skips RHS when LHS is false, so the last-position OOB read no longer happens. Lesson 19 uses the canonical idiom; the nested-`if` workaround is gone.

**`layernorm(M)` row-wise matrix overload.** Returns a matrix of the same shape with each row normalised to mean 0, std 1. Lessons 12, 13, 14 use the matrix overload, no per-row loop.

Example: `H_normed = layernorm(H);` — shape (T, d_model), per-row mean=0 std=1.

### rustlab 0.2.0

**Vector + 1×N matrix arithmetic.** `vec + 1×N_matrix`, `vec .* 1×N_matrix`, etc. — implicit broadcasting promotes both sides. The `(W * x')'` returns-a-matrix path no longer breaks per-step updates like `x = x + alpha * f(x)`. Lessons still use the explicit `M(1)` row-extract and `x * W'` patterns in places because the workarounds make the type story pedagogically explicit.

**`M([3, 1, 2], :)` row gather.** Returns a matrix of those rows. `M([3, 1, 2])` returns a column-major linear gather (introduced in 0.3.0). For ordered row gathers, prefer `M(rows, :)` for clarity.

Example: `H_perm = H([3, 1, 2, 5, 4], :);` — gather rows in any order.

### rustlab 0.1.x

**`seed(n)`.** `seed(N)` sets the global RNG to a deterministic state; subsequent `rand` / `randn` / `randi` / `sprand` calls are bit-stable. `seed()` (no argument) re-randomises from system entropy. Lessons 04 and 05 originally used a sin/cos pseudo-random matrix and a hand-set `draws` vector with TODO markers; both have been updated to use `seed(N)` followed by `randn` / `rand`.

Example: `seed(42); E = randn(8, 6) * 0.1;` — bit-identical across runs.
