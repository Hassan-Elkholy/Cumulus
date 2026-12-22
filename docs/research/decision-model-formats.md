# Decision-model prompt formats (for `LogprobDecider`)

Researched 2026-11-09. Sources were read through a fetch tool that summarises
pages; where a number or string below comes from such a summary and was not seen
verbatim, it is marked "unconfirmed". Line references are approximate for the
same reason (the tool counted lines in pasted text). Nothing downloaded was
executed or installed. Re-check the "unconfirmed" items against a live model
before relying on them.

All four models are Qwen3.5-4B fine-tunes that answer with one option label as
the next token. Probability = softmax(label log-probability / temperature) over
the option labels only. Our client renders the prompt, calls `/v1/completions`
(raw prompt, `max_tokens=1`, `logprobs=20`) and reads the first token's top
log-probabilities. Labels outside the top 20 get the minimum seen value.

## Summary

| Model | Template | Labels | Label token | Temperature (code default) |
|---|---|---|---|---|
| h2o-lightning-4b (one-way) | ChatML, empty think block, assistant prefilled with `Answer:` | `A..Z a..z` (then more, max 255) | space-prefixed (` A`) | choice 0.75, yes/no 0.8 |
| JevK5 v0.3 | ChatML, empty think block, JSON user message | `A..P` (max 16 per pass) | bare (`A`) | 1.22 |
| Plumb-4B | same as JevK5 (runs on the jevk5 runtime) | `A..P` | bare | 2.07 |
| decider-4b | raw text, no chat template, no BOS | `A..J`, then `A..Z`, then two-letter (max 255) | bare, after `(` | choice 2.098, yes/no 2.795 (v2.1 fitted) |

## 1. h2oai/h2o-lightning-4b

Files (all at `https://huggingface.co/h2oai/h2o-lightning-4b/raw/main/`):
`serve_config.json`, `h2o_lightning_shim.py` (148 kB), `README.md`, `LICENSE`.

Prompt (shim: `Contract.question_prompt` -> `question_parts` -> `render_chat`;
`serve_config.json` keys under `prompt`: `layout: "plain"`, `chat_template: true`,
`enable_thinking: false`, `state_compact: true`, `prefill: "Answer:"`):

```
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
record: {record}
question: {instructions}
options:
A) {name}: {description}
B) ...<|im_end|>
<|im_start|>assistant
<think>

</think>

Answer:
```

- system (single string, sentences joined by one space): "You are a decision
  engine. You read a record and answer one question about it by choosing
  exactly one option. Reply with a single letter."
- record: string verbatim, otherwise compact JSON (`separators=(",", ":")`).
  Empty instructions fall back to "Answer the question below.".
- yes/no (`options_of`): options are `true` then `false`, descriptions from
  `criteria["true"|"yes"]` / `criteria["false"|"no"]`, defaulting to "the
  statement holds" / "it does not". We always use the defaults (our `YesNo`
  has no criteria).
- choice: names are the criteria keys, description is the value (falls back to
  the name when None).
- Labels: `serve_config.json` `labels` list, in order: A-Z, a-z, then Greek
  letters and word fragments, `max_options` 255. We use only A-Z a-z.
- Label token: `Shim.check_backend` tokenizes `prompt + " " + label` and
  requires exactly one new token, so the scored token is the space-prefixed
  letter. The prompt itself ends with `Answer:` and no trailing space. (The
  leading-space reading is inferred from that code, not stated outright.)
- Readout (`VLLM.label_logprobs`): `max_tokens=1`, `temperature=0`, stock vLLM
  `logprob_token_ids`; we use `logprobs=20` instead, which is why labels must
  appear in the top 20 (missing -> floor).
- `probabilities(logprobs, T)`: divide by `max(T, 1e-3)`, softmax. T from
  `serve_config.json` `temperature`: choice 0.75, noul 0.8, score 0.65 (image
  1.0). `noul_floor` is 0 as shipped, so no yes/no snapping. `PROFILE=di`
  (re-read when top probability < 0.8) is optional and not implemented.
- One-way vs two-way: the card says one-way is plain causal attention as stock
  vLLM reads a prompt; two-way needs the authors' vLLM build. The two-way
  temperatures in the config equal the one-way ones. Stock vLLM ignores the
  two-way flag, so we run in one-way mode.
- Not read: the last 47 kB of the shim (answer loop, `PROFILE=di`).
- Licence: weights Apache-2.0 (README front matter `license: apache-2.0`, built
  on Qwen/Qwen3.5-4B, Apache-2.0). `LICENSE` is the stock Apache text with an
  "Alibaba Cloud" copyright template line. The card does not state a licence
  for the shim code; we do not use it.

## 2. JevK5 (allebee/jevk5)

Sources (`https://raw.githubusercontent.com/allebee/jevk5/main/`):
`jevk5/prompt.py` (prompt), `jevk5/gguf.py` (llama-server client reading
log-probabilities), `jevk5/runtime.py` (CUDA readout), `MODEL_CARD.md`,
`NOTICE`.

Prompt (`SYSTEM`, `CHAT_TEMPLATE` ~lines 21-32, `messages()` ~line 34):

```
<|im_start|>system
Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>
<|im_start|>user
{"evidence": <state>, "criterion": "<instructions>", "options": [{"letter": "A", "description": "<id>: <text>"}, ...]}<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- The user message is `json.dumps(payload, ensure_ascii=False)` with default
  separators and key order evidence, criterion, options.
- `decision_options()`: noul options `true`, `false`, description from criteria
  or "The proposition is {k}."; choice options are the criteria keys with
  `"id: description"` (description empty -> the id); score options are `"0"`,
  `"1"`, ... with the level text. Text is always `"{id}: {description}"`.
- `criterion` is the question's `instructions` (`gguf.py` ~line 130 passes
  `question["instructions"]`).
- Labels: `LETTERS = "ABCDEFGHIJKLMNOP"`, at most 16 per pass; more options are
  split into groups ("knockout" or "tree") over several passes. We do not
  implement the multi-pass path and reject more than 16 options.
- Label token: encoded bare (`add_special_tokens=False`, no leading space),
  must be one token (`runtime.py` ~lines 82-85). The answer position is right
  after the empty think block. `gguf.py` matches `top_logprobs` keys with
  exact `seen.get(LETTERS[i], floor)`; the floor there is min seen minus 2.0
  (`MISSING_MARGIN`). We use plain min seen as instructed.
- Normalisation: softmax over the declared letters only, logits / temperature
  (`gguf.py` ~lines 139-142). Temperature comes from `jevk5_config.json`
  `temperature`: model card says 1.22 for v0.3 (v0.2: 1.532). Knockout
  temperature 0.93 (v0.3) only matters for >16 options.
- Note: `gguf.py` first calls llama-server `/tokenize` with `parse_special:
  true` and sends token ids. We send text to vLLM, whose tokenizer parses
  special tokens in prompt text by default; unconfirmed for every vLLM version.
- Licence: code Apache-2.0 (`LICENSE`), weights Apache-2.0 (`MODEL_CARD.md`,
  weights repo `alibiserikbay/JevK5`). `NOTICE`: prompt and readout adapted
  from SemIf (TheoLeeCJ), MIT; base Qwen3.5-4B Apache-2.0; replay data
  includes CC-BY-SA sets (BoolQ, ARC), each under its own licence.
- Uncertain: which JevK5 version a given deployment serves (v0.2 vs v0.3 have
  different temperatures). `jevk5` in `FORMATS` uses v0.3's 1.22.

## 3. Plumb-4B (crh225/plumb-4b)

Files: `README.md`, `jevk5_config.json` (`{"temperature": 2.07}`), `NOTICE`,
`NOTICE-jevk5`, `LICENSE`, `chat_template.jinja` (7.76 kB, same size as
h2o-lightning-4b's), `model.safetensors` (8.41 GB).

- Format: the card says it runs on the open `jevk5` runtime and is fine-tuned
  from JevK5 v0.2. Same prompt as section 2. I could not find a prompt
  definition in the plumb repo itself (its own repo, github.com/crh225/plumb,
  was not read). Treat "identical to JevK5" as probable, not verified.
- Temperature: single T = 2.07 (`jevk5_config.json` and card), fitted on
  held-out decisions.
- v5.2 readout (card): yes/no probabilities inside the non-credit band are
  snapped to the nearest boundary and score questions use T = 1.2; choice is
  unchanged. This is a post-processing step on the runtime side and weights
  are unchanged. We do not implement the snapping (the exact band and rule
  were not read).
- Licence: weights Apache-2.0 (card says so; `LICENSE` is the stock Apache
  2.0 text with the copyright template left unfilled). `NOTICE`: copyright 2026
  Christopher House; JevK5 v0.2 (Apache-2.0), Qwen3.5-4B (Apache-2.0), prompt
  and readout from SemIf (MIT), public replay datasets each under their own
  licence (MNLI, WANLI, BoolQ, banking77, ARC, CommonsenseQA, MMLU-Pro).
  Apache-2.0 is permitted for weights by CONVENTIONS section 2; the dataset
  mix (CC-BY-SA subsets) is the only thing worth an ADR-level look.

## 4. decider-4b (Mapika/decider)

Sources (`https://raw.githubusercontent.com/Mapika/decider/main/`):
`decider/prompt.py` (layout, `label_table`, `letter_ids`),
`decider/systemone.py` (question and option text), `decider/engine_gguf.py`,
`MODEL_CARD_4B.md`; HF `Mapika/decider-4b` `decider_config.json`, `README.md`.

Prompt (plain layout, default; `prompt.py` ~lines 130-155; no chat template,
`add_special_tokens=False`, so no BOS):

```
Context:
{state}

Question: {question}
Options:
(A) {option}
(B) {option}
Answer: (
```

- Multiple questions: `Question k:` / `Answer k: (` blocks in one prompt, each
  slot read at its final `(`. We send one question per prompt, so no numbers.
  A schema-first layout also exists (question block first, opt-in, less
  accurate); not implemented.
- State (`systemone.py` `render_state`): string verbatim, else
  `json.dumps(..., ensure_ascii=False)` with default separators. Upstream also
  annotates arrays of 8+ items with `_index` fields; we do not.
- Question text = `instructions` alone (criteria become option text). Yes/no:
  options `no` (index 0) then `yes` (index 1); empty instructions become
  "Which answer fits the context?". Choice: `name` or `name: description`,
  criteria key order (upstream may shuffle during training/eval; unconfirmed
  in the engine). Narrow layout `(A)..(J)` up to 10 options; wider sets use
  `A..Z` then two-letter labels (not implemented, we reject more than 10).
- Score: upstream by default turns each level into its own yes/no row
  ("Proposed answer: ... Does the proposed answer fit?"). Not implemented.
- Label token: bare, `tok.encode(name, add_special_tokens=False)` and must be
  one token (`prompt.py` `label_table` ~lines 38-55). The slot is the token
  after `(`.
- Normalisation: softmax over the valid letters (padding masked to -inf) with
  per-slot temperature (`scaled_softmax`, body not read).
- Temperature (`decider_config.json`, version string `4b-v2.1`): global 2.173;
  per type choice 2.098, noul 0.05, score 3.152. The 0.05 noul value is tuned
  for a benchmark's 0.2-0.8 band rule; the same file says an NLL-fitted noul
  temperature is 2.795, which is what we use. Parent (v1) values were 1.099 and
  1.11 / 1.56 / 1.287.
- VERSION UNCERTAINTY: the task asked for v2. The GitHub model card describes
  v2.1 (v2 under tag `v2`); the HF README on `main` says it holds v3
  (2026-10-20) while `decider_config.json` on `main` said `4b-v2.1`. These
  disagree and may be a fetch-cache artefact. Which temperatures belong to the
  weights you serve must be checked against that deployment's own
  `decider_config.json`; the prompt layout is the same in everything I read.
- Licence: weights Apache-2.0 (HF front matter), code Apache-2.0 (`LICENSE`).
  Base Qwen3.5-4B-Base. The card warns that some training sources carry their
  own terms (IconQA, ScienceQA, TQA non-commercial; RAVEN no data licence).
  That concerns training data, not the weights licence, but it is a risk flag
  for a strict reading of CONVENTIONS section 2.

## Generic format

Not a research item: a plain chat prompt (context, question, `A. option`
lines, "Answer with the option letter only.") with a caller-supplied chat
template string (`{system}` / `{user}` placeholders, ending at the start of
the assistant reply). For Qwen3 style models add the empty think block to the
template yourself. Not fine-tuned for decisions, so probabilities are not
calibrated; temperature defaults to 1.0.

## Open items

1. Exact `h2o` label tokens in vLLM (leading space) and the single-token check
   should be verified against a live server (`/tokenize` of " A").
2. Whether stock vLLM completions parse `<|im_start|>` in prompt text as
   special tokens for each served model (expected yes).
3. Plumb's prompt definition in github.com/crh225/plumb (not read).
4. decider-4b version and its temperatures (above).
5. Plumb v5.2 yes/no snapping and h2o `PROFILE=di` re-read are not implemented.
