# Qwen4-35B-A3B in Q8 on a DGX Spark (GB10) — a measured recipe

Everything below was measured on one machine, with one build, using the flags in
this document. Where a number is estimated, computed, or borrowed from someone
else's hardware, it says so. Where a measurement is missing, it says that too.

*Deutsche Fassung: [README.de.md](README.de.md)*

*By [MichaelS1011](https://github.com/MichaelS1011).*

**Bottom line:** 58 GiB of Q8 weights, 393k tokens of context, **97 tok/s on
code** and **42–44 tok/s on prose** single-stream (**51** with the prose
profile), **150 tok/s across three parallel streams**, 36 s load time — on
121 GiB of shared LPDDR5X, with no HBM anywhere. The single biggest lever was not
a flag: it was quantizing **one
tensor of the draft head** to 2 bit, which took code decode from 85 to 97 tok/s
with unchanged draft acceptance and byte-identical output at `temperature=0`.

![Qwen4-35B-A3B in Q8 on one DGX Spark GB10 — measured headline numbers](docs/img/social.png)

## Four things worth your time

1. **A 2-bit output head is free speed.** The MTP draft head ships as Q8_0
   (2.0 GB). Quantizing the whole head loses acceptance and gets *slower*.
   Quantizing **only `output.weight`** to Q2_K (515 MB → 159 MB) takes code
   decode from 85.0 to 97–107 tok/s, keeps acceptance at 81 %, and produces
   byte-identical output at `temperature=0`. One tensor, no quality trade (§5).
2. **Decode is latency-bound, not purely bandwidth-bound.** A fixed 34 ms per
   step goes on draft head, sampling and launch overhead; only the remaining
   part scales with bytes. That is why shrinking the draft from 2.0 GB to 1.6 GB
   buys ~14 %, while doubling batch size buys 2 % (§5.4, §6).
3. **One appended sentence in the system prompt can cost you 48 seconds.**
   It invalidates llama.cpp's KV cache from byte 0. The same text at the end of
   the last user message keeps the cache warm and finishes in 0.6 s (§7.3).
4. **The code setting is not the prose setting.** Prose accepts only 26–36 % of
   drafts, so drafts 2–5 of the default chain are mostly wasted bandwidth.
   `n_max 2 / p_min 0.4` gives **51.2 tok/s against 44.4** (+15 %) on the same
   prompt, in four sessions. It is a trade, not a free win: on code the same
   setting measures 74.4 against 102.8, so it stays a second startup profile,
   not the default (§5.7).

---

## 1. Summary

All decode numbers: 400 generated tokens, `temperature=0`, server-side timings,
median of n runs, one request at a time. Thinking is disabled in every request
(`enable_thinking: false`, `reasoning_effort: "off"`); with it on, the same prompt
emits reasoning tokens first, so neither the token count nor the wall time is
comparable. "Bench" = separate instance on port 8021; "live" = the production
unit on port 8000 behind the OpenAI-compatible endpoint. Both run the same binary
and the same flags except where noted.

| Metric | Value | Notes |
|---|---|---|
| Decode, 1 stream, code | **104.9 tok/s** (97.8–105.0) | bench, 73k context, n=3; three sessions over 102–107 |
| Decode, 1 stream, code | **97.4 tok/s** (96.2–97.6) | same flags as live: 393k context, 3 slots, n=3 sessions |
| Decode, 1 stream, code | **93.4 tok/s** | live, OpenAI endpoint, streaming, 400 tok in 4.27 s |
| Decode, 1 stream, code, `temp 0.3` | 91.9 tok/s | sampling costs ~10 %, see §5.6 |
| Decode, 1 stream, code, `temp 0.7` | 92.2 tok/s | same cost; it is sampling, not the value |
| Decode, 1 stream, prose, `n_max 5` | **42–44 tok/s** | 42.1 (41.6–44.3) in the earlier session; 44.4 (44.2–44.7) re-measured 2026-12-11 at 393k/3; acceptance 26–36 % |
| Decode, 1 stream, prose, prose profile | **51.2 tok/s** (50.7–51.7) | `n_max 2`, `p_min 0.4`, 393k/3, four sessions; +15 % over the 44.4 default, §5.7 |
| Decode, 1 stream, code, prose profile | 74.4 tok/s (72.4–75.6) | one session at 73k/1 slot; 102.8 with the code profile in the same pass; the cost of the trade, §5.7 |
| Decode, agent turn, 4k prompt | 93 tok/s | n=3, acceptance 88 % |
| Decode, agent turn, 35k prompt | 55–85 tok/s | wide spread, acceptance 63–91 %, see §11.3 |
| Decode, 3 streams | **150.0 tok/s** aggregate (136.4–151.9) | n=4; 50 tok/s per stream |
| Tokens per forward pass | 5.00 | at 81.2 % acceptance, 49.9 ms/step |
| Draft head | 1,633,332,896 B | Q8_0 except `output.weight` = Q2_K, sha256 `91cec484…` |
| Context | 393,216 tokens, unified | one shared pool across 3 slots (131,072 each) |
| Prefill, 8k prompt | **2,397 tok/s** | measured 2026-12-04, box otherwise idle; 2,245 at 86k (§6) |
| Prefill, same prompt, second instance resident | 1,500–1,800 tok/s | two models on one box; not a flag effect (§6) |
| Model load time | 36.1 s | warm page cache |
| Memory | 62 GiB used, 58 GiB available | weights mmap'd (54 GiB page cache) |
| Power / temperature | 36–65 W / 67 °C | 2,522 of 3,003 MHz |
| MTP acceptance, code | 81.2 % | 394 drafts, 320 accepted, deterministic per prompt |

Two numbers that look contradictory and are not: **104.9** and **97.4**. Both
are the same recipe at 400 tokens. The difference is the context pool — 73,728
versus 393,216 — and it is reproducible in both directions (§5.5). If you run a
small context, you get the higher number.

---

## 2. Hardware and software

| | |
|---|---|
| Device | NVIDIA DGX Spark, GB10 (Grace-Blackwell, aarch64) |
| Memory | 121 GiB usable, LPDDR5X, **273 GB/s**, no HBM |
| CPU | 20 Arm cores |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia |
| Driver | 580.178.04 |
| CUDA | 13.0 |
| llama.cpp | `1.1.1-dev`, commit `1579b02` (runtime), master build (quantization) |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release`, cmake 3.28.3 |

The defining property of this box is the **absence of HBM**. The 273 GB/s are
the bottleneck for everything that streams weights per token — and the reason
this model only gets fast with MoE plus speculative decoding.

---

## 3. The model

`Qwen4-35B-A3B`, Unsloth Dynamic **UD-Q8_K_XL**, split into two shards, plus the
vision projector and the MTP draft head:

```
Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf   40.5 GB
Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf   21.8 GB
mmproj-F16.gguf                                 vision projector
mtp-Q8_0.gguf                                   2.0 GB  original draft head
mtp-Q8-headQ2_K.gguf                            1.63 GB our variant (§5.2)
```

**62.3 GB for the two shards = 58.0 GiB of weights.** The projector (0.9 GB) and
the draft head (2.0 GB) come on top. The draft head is not part of the Q8 weight
count: it is only read by the draft model.

Metadata read from the GGUF:

| | |
|---|---|
| Layers | 41 |
| Experts | 256, **8 active** per token |
| Embedding | 2048 |
| Attention heads | 16, KV heads 2 |
| Key/value length | 256 |
| Training context | 1,048,576 |
| `qwen4exp.attention.indexer.top_k` | **2048** |

41 = 40 transformer blocks (10 × [3 Gated DeltaNet + 1 sparse attention]) plus
the 1-layer MTP head. §5 and §8.2 count the 40 blocks.

### Why Q8

Because it is the quality variant and it fits. The arithmetic:

```
58.0 GiB of weights
− 20.3 GiB PLE table      (indexed per token, not streamed)
−  4.3 GiB dense parts
= 33.4 GiB of experts
```

So each token streams:

```
4.3 GiB (dense) + 33.4 GiB × 8/256 (experts) = 5.34 GiB  (= 5.74 GB)
```

Decode sits close to that budget: one step reads roughly 11 GB — the dense
weights once, the expert slice for every verified token, the output head and the
draft head — in about 50 ms. That is **~230 GB/s of the 273 GB/s peak** (§6 has
the measured split). Prefill is the part that is kernel-bound. Decode is close to
the memory wall, which is why the only lever left there is tokens per step.

---

## 4. The command line

The full unit is in [`qwen4-llama.service`](qwen4-llama.service). Its paths
assume the layout that §9 creates under `$HOME`.

```
llama-server \
  -m .../UD-Q8_K_XL-00001-of-00002.gguf \
  --mmproj .../mmproj-F16.gguf \
  --alias Qwen4-35B-A3B \
  -ngl 99 \
  --ctx-size 393216 --parallel 3 --kv-unified \
  --batch-size 4096 --ubatch-size 2048 \
  --cache-ram 24576 \
  --jinja --flash-attn on \
  --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 5 \
  --spec-draft-p-min 0.3 \
  --model-draft .../mtp-Q8-headQ2_K.gguf \
  --threads 20 --host 0.0.0.0 --port 8000 --metrics
```

`--host 0.0.0.0` makes the server reachable from every interface of the machine
without authentication. On a trusted home network that is acceptable; if it is
not, add `--api-key` (the server then rejects requests without it) or bind to
`127.0.0.1` and reach it over a tunnel.

Flag names were verified with `llama-server --help` at commit `1579b02`;
upstream renames them occasionally, so check yours.

### Flag by flag

| Flag | Why |
|---|---|
| `-ngl 99` | everything on the GPU; with unified memory this is the only sensible value |
| `--ctx-size 393216` | 393k token pool. Costs RAM at startup, not per request — but see §5.5: it costs 5–7 % decode |
| `--parallel 3` | three slots. Three agent subagents run without queueing; the pool is shared |
| `--kv-unified` | **required** for multiple slots with long context: one shared KV pool instead of fixed partitioning |
| `--batch-size 4096 --ubatch-size 2048` | the sweet spot, see the tuning table |
| `--cache-ram 24576` | 24 GiB of KV state kept in host RAM; turns follow-up requests into cache hits |
| `--jinja` | needed for tool calling and reasoning control |
| `--flash-attn on` | without FA, prefill is noticeably slower |
| `--lazy-mode on -ot per_layer_token_embd=CPU` | keeps the PLE table in host RAM: measured neutral on throughput, 20 GiB less in use than leaving it on the GPU |
| `--spec-type draft-mtp --spec-draft-n-max 5 --spec-draft-p-min 0.3` | MTP with **five** draft tokens and a confidence cutoff. More drafts already helped with the Q8 head (3 → 5 drafts: 76.6 → 85.0); the small head moves the peak to 5 (§5.3) |
| `--model-draft .../mtp-Q8-headQ2_K.gguf` | our re-quantized head, 1.63 GB instead of 2.0 GB (§5.2) |
| `--threads 20` | all cores |

### What tuning actually bought

| Change | Prefill (8k) | Cold start 86k | RAM |
|---|---|---|---|
| Baseline (131k ctx, 1 slot) | 1,728–1,742 tok/s | 66.9 s | — |
| **393k ctx + `--kv-unified` + b4096/ub2048** | **2,397** | **38.6 s** | ~100 GB |
| `--parallel 2` → `3` | — | — | three agent streams without queueing |
| additionally b8192/ub4096 | +2 % in its A/B run | — | +9 GB → **rejected** |

These flags were changed as a group, so we did not isolate each one. The
plausible causes are the ubatch size (more tokens per kernel launch) and
`--kv-unified` (no fixed split between slots); the context size itself is not one
of them, since prefill here is compute-bound, not bandwidth-bound (see §6). The
separate b8192/ub4096 test supports this: doubling it again bought only 2 %.

---

## 5. Speculative decoding: one drafter, one newly quantized tensor

MTP (multi-token prediction) is built into the model: the model predicts the
next token, the server verifies several at once. This section is the whole story
of how we got from 85 to 97 tok/s without touching a single weight of the target
model.

### 5.1 Why the draft head was the bottleneck

The MTP head ships as a separate Q8_0 file (2.0 GB). Every draft token reads the
full `output.weight` of that head — it is not cached across draft positions
(`qwen4exp.cpp:683-686`). At five draft tokens per step that is five full reads
of 515 MB. On a 273 GB/s box that is real time, and it sits in the part of the
step that does not shrink with acceptance.

Measured split of one step (49.9 ms, 5.00 tokens per step):

```
fixed part     34 ms   draft head reads, sampling, launch overhead
bandwidth part 16 ms   target model, ~249 GB/s marginal
```

So: reduce bytes in the *draft head*, not in the target model.

### 5.2 Quantizing one tensor

`llama-quantize` can override a single tensor's type. Requantizing **only**
`output.weight` to Q2_K keeps everything else at Q8_0:

```bash
llama-quantize --allow-requantize \
  --output-tensor-type Q2_K \
  mtp-Q8_0.gguf mtp-Q8-headQ2_K.gguf Q8_0
```

```
input   2,006,806,176 B   Q8_0
output  1,633,332,896 B   Q8_0, output.weight = Q2_K (159 MB instead of 515 MB)
sha256  91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
```

That hash is reproducible: the command above regenerated the byte-identical
file from the original head in 3.3 s on our box, with both builds named in §9.
It is the hash of **our copy** of the head; the upstream file was updated after
we downloaded it, so its hash differs — §9 has both hashes and what that means
for reproducing this table. Measured on code,
400 tok, `temp 0`, n≥3:

| Draft head | Code decode | Acceptance | Tokens/step |
|---|---:|---:|---:|
| Q8_0, all tensors (`mtp-Q8_0.gguf`) | 85.0 tok/s | 80.6 % | 4.94 |
| Q4_K, `output.weight` only | 93.2 | 79.3 % | — |
| Q3_K, `output.weight` only | 92.1 | 77.5 % | — |
| **Q2_K, `output.weight` only** | **102–107** (median 103) | **81.2 %** | **5.00** |
| full file Q6_K | 87.6 | — | — |
| full file Q4_K_M | 88.7 | — | — |

The last two rows are the trap: quantizing the **whole** head to Q6_K or Q4_K_M
is *slower* than the original, because those files lose acceptance on the parts
that matter. Only the output matrix tolerates 2 bit.

![Draft head variants, code decode, same prompts and settings](docs/img/headquant.png)

**Quality check.** Same prompt, `temperature=0`, Q8 head versus Q2_K head:

```
82e2c471f557ec61b5c8d4eb370c03be   1441 bytes
diff                                empty
```

Byte-identical. The target model is untouched; the draft only proposes, and at
greedy decoding the verifier produces the same tokens either way.

### 5.3 How many draft tokens

More drafts only pay off when each one is cheap, so the sweep is per head. All
rows: code prompt, 400 tokens, `temperature=0`, same box, n=3:

| Draft head | `--spec-draft-n-max` | Code decode |
|---|---:|---:|
| built-in MTP layer (no `-md`) | 3 | 57.8 |
| Q8_0 file, 2.0 GB | 3 | 76.6 |
| Q8_0 file, 2.0 GB | 4 | 80.9 |
| Q8_0 file, 2.0 GB | 5 | 85.0–87.8 |
| **Q2_K output head, 1.63 GB** | **5** | **102–107** |
| Q2_K output head, 1.63 GB | 6 | 101.2 |

The trend is monotone up to five in every series. With the Q8 file, going from 3
to 5 drafts already bought 11 %; with the smaller head the same setting lands at
100+. An earlier version of this recipe recommended a single draft token — that
came from a different head and a different `p_min`, and we cannot reproduce it
with the current file. Position 6 is accepted only 10 % of the time, which is why
6 adds nothing.

The upstream release notes point the same way from the other side: the gain of
their December draft-head update sits in draft tokens 2 and 3, which is why they
recommend `--spec-draft-n-max` 2 or higher.

`n_max 1` was not re-measured on the code prompt with the small head. Since the
curve is already flat at six, five is the measured peak for code — not
necessarily the mathematical optimum. On prose the same setting is not optimal;
§5.7 has that sweep.

### 5.4 Rejected: `--spec-draft-n-ubatch 8`

Decode was within the spread (101.8 vs 103.5), but prefill dropped consistently
by 20 % (1,475 vs 1,853 tok/s on the same prompt), which turns a 19 s TTFT at
35k into 24 s. Not worth it.

### 5.5 What the context pool costs

| Context / slots | Code decode | Note |
|---|---:|---|
| 73,728 / 3 | **104.9** | one clean run, n=3 |
| 65,536 / 3 | 100.6 | |
| 131,072 / 3 | 98.0 | |
| 131,072 / 1 | 101.1 | slot count makes no measurable difference |
| 393,216 / 3 | **97.4 / 97.6 / 96.2** | three independent sessions |
| 393,216 / 1 | does not start | kernel kills the process — the KV pool does not fit |

So a large pool costs **5–7 %** decode. The intermediate points are not perfectly
monotone (65k measures lower than 131k/1), so part of that range is run-to-run
scatter; the 393k row is the only one reproduced three times. If you do not need
393k, 131k gives you the same speed within noise and much more headroom.

### 5.6 Sampling costs 10 %, not 2 %

| `temperature` | Code | Prose |
|---|---:|---:|
| 0.0 | **102–104** | 42–44 |
| 0.3 | 91.9 | 39.2 |
| 0.7 | 92.2 | ~39 |

The drop happens as soon as sampling starts, and it does not get worse at 0.7.
That is the rejection-sampling path: with `temperature=0` a rejected draft is
simply discarded, with sampling it has to be re-sampled. If you quote a number
for a chat client, quote ~92, not 103.

### 5.7 The prose profile: fewer drafts, higher `p_min`

The code optimum is not the prose optimum. Prose accepts only 26–36 % of drafts,
so drafts 2–5 of a five-token chain are mostly wasted bandwidth. One sweep on the
prose prompt (400 tokens, `temperature=0`, 393k pool / 3 slots, n=3 per session)
gives:

| `n_max` / `p_min` | Prose decode | Acceptance | Tokens/step |
|---|---:|---:|---:|
| 5 / 0.3 (default) | 44.4 (44.2–44.7) | 26.2 % | 2.11 |
| 4 / 0.3 | 46.7 (45.2–47.5) | 31.1 % | 2.09 |
| 3 / 0.3 | 45.5 (45.4–46.1) | 34.6 % | 1.90 |
| 2 / 0.3 | 48.5 (48.1–49.4) | 46.3 % | 1.88 |
| 1 / 0.3 | 47.9 (47.1–48.0) | 61.7 % | 1.60 |
| 2 / 0.5 | 49.3 (49.3–49.5) | 58.2 % | 1.83 |
| 3 / 0.5 | 49.8 (49.5–50.1) | 48.4 % | 2.02 |

The `n_max` column at `p_min` 0.3 is not monotone — four drafts beat three, and
two beat both — but the bigger lever turned out to be `p_min`. A second sweep at
`n_max 2` (two sessions unless noted):

| `p_min` | Prose decode | Session range | Sessions |
|---|---:|---|---:|
| 0.30 | 48.5 | 48.1–49.4 | 1 |
| 0.35 | 51.8 | 50.9–52.5 | 2 |
| 0.38 | 50.5 | 49.6–51.4 | 2 |
| **0.40** | **51.2** | **50.7–51.7** | **4** |
| 0.45 | 48.9 | 48.4–49.4 | 2 |
| 0.50 | 49.3 | 49.3–49.5 | 1 |

0.35–0.40 is a plateau, not a spike, and both edges fall back to ~49. We quote
0.40 because it rests on four sessions; the twelve individual runs behind it span
49.4–51.8. Against the same-session default (44.4) that is **+15 %**, against the
42.1 published earlier **+22 %** — and the acceptance is identical in all four
sessions: 383 drafts proposed, 189 accepted, 49.3 %, 1.90 tokens per step.

Note that `n_max 1` has the *highest* acceptance (61.7 % at 0.3, 70 % at 0.5) and
is still slower than two drafts. The gain is not "fewer drafts", it is dropping
the drafts that would be rejected anyway.

This is a **second profile, not a switch**. `n_max` and `p_min` are startup
flags, so the server has to restart. The default stays at `n_max 5 / p_min 0.3`
because that is the code optimum; use the profile only when the box serves
mostly prose.

**What it costs on code.** Same bench instance, same 73k/1-slot configuration,
one session, n=3 each: code **102.8 tok/s** (99.1–103.6) at `5 / 0.3` and
**74.4** (72.4–75.6) at `2 / 0.4`; prose **44.6** (44.6–44.9) and **51.5**
(50.0–51.5) in the same pass. The profile trades ~28 % of code throughput for
~15 % on prose. That is why it is an alternative and not the replacement: it pays
only if most of the tokens are prose, not code or tool calls. Running both
profiles side by side is not a way out on this box: a second full instance
swapped the box and starved code requests (§10).

```bash
--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.4
```

The repo has that as a second unit, [`qwen4-llama-prose.service`](qwen4-llama-prose.service).
Both units bind port 8000, so they are alternatives, not a pair: stop one before
you start the other.

**DFlash is not the answer.** The official `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`
(420 MB, five blocks, block size 8, sliding window 2,048) runs in this build
with `--spec-type draft-dflash`, but it is slower on both workloads: prose
**42.4** at k=3, 38.5 at k=5, 35.2 at k=7 (acceptance 25.4 % → 10.3 %); code
**76.1** at k=7 (42.0 % acceptance). It proposes up to eight tokens per block,
but only ~10 % of the long blocks survive verification, and the cost per step
rises with k. At 35k context it collapses entirely (§10). MTP stays.

---

## 6. Where the time goes, and where prefill stops

One decode step, measured:

```
49.9 ms total = 34 ms fixed + 16 ms bandwidth
                │             │
                │             └── target model, marginal 249 GB/s = 91 % of peak
                └── draft head reads, sampling, graph launch
```

That 34 ms is why the recipe is about *bytes in the draft*. At ~11 GB per step
and 49.9 ms a single stream moves ~220 GB/s, about **80 %** of the ~273 GB/s
peak. The 150 tok/s aggregate is llama.cpp's limit with three slots, not the
box's; because the three sequences share their weight reads, you cannot scale
that 80 % by 1.5, and we never measured the aggregate byte rate. An earlier
version of this file said 99 %; that was wrong.

Prefill is a different story: llama.cpp's MoE path launches one small matrix
multiply per expert per layer, so the tensor cores stay mostly idle. vLLM fuses
the same work into a single kernel and reaches ~1.9–2.5× the throughput (§8). No
flag we tried moved prefill further.

| Prompt | Prefill | Wall time |
|---|---:|---:|
| 8k | **2,397 tok/s** | 3.7 s for 7,225 tokens |
| 33k | 2,324 tok/s | 14.4 s for 33,025 tokens |
| 86k | 2,245 tok/s | 38.6 s for 86,025 tokens |

Measured 2026-12-04 with one server instance on the box. **These numbers need an
idle box.** With a second llama-server resident — our benchmark instance next to
the live unit — the same class of prompts measures **1,500–1,800 tok/s**, and that
is not a flag difference: both processes copy 58 GiB of weights into device
memory, the page cache cannot hold both, and every prefill starts re-reading from
NVMe. We could not re-verify the idle numbers on 2026-12-09 because the machine
was in production use; the draft-head change cannot affect prefill, since
speculative decoding only runs during decode.

Ruled out by measurement:

| Suspect | Measurement | Result |
|---|---|---|
| Thermals / power | 36–65 W, 67 °C, 2,522/3,003 MHz | not the limit |
| Prompt length | 2,397 tok/s at 8k vs. 2,245 at 86k | 6 %, not the limiter |
| Small prompts | cost per token rises on short prompts | ubatch underfill, expected |

![Prefill throughput vs. prompt length, and the prefix-cache effect](docs/img/chart.png)

---

## 7. Client integration: what no benchmark tells you

An agent client (Qoder, in our case) behaves nothing like a chat window. Five
things must be set correctly, or you leave most of the performance on the table.

### 7.1 Set the context window honestly

The client compacts the conversation at ~80 % of its configured window. At 120k
it summarizes at **96k** — in the middle of work, several times per session. At
200k that moves to ~160k. The window costs **no** extra RAM, because the KV pool
is reserved in full at startup anyway.

With `--parallel 3` sharing the 393k pool, the honest per-stream ceiling is
**131,072** (393,216 ÷ 3). Set the client to that: three agent streams then run
with a full window each, and a fourth queues instead of starving the others.

### 7.2 Tool definitions are the biggest cost you control

An agent prompt carries 20–24k tokens of tool schemas alone. An audit of our
own client logs found **14 tools used never or almost never** (VideoGen,
create_team_task, TaskCreate, NotebookEdit, ImageSearch, Monitor…). Removing
them saves **5–5.6k tokens per request**, permanently, with no quality loss.

### 7.3 The prefix cache trick (the important one)

**Rule: never put extra instructions in the system prompt. Append them to the
end of the last user message.**

The reason is the KV cache. llama.cpp recognizes a prompt when its beginning is
byte-identical to a previous one. Measured on this machine:

```
Request A (cold)                48,587 tokens → 24.3 s
Request B (A + 383-token tail)  48,970 tokens →  0.6 s   (only 383 recomputed)
```

~40× faster, 127× fewer computed tokens. (The chart in §6 runs the same test on a
33k prompt: 16.5 s → 0.5 s, 33×, 98.5 % served from cache. Different prompt, same
mechanism — the factor scales with how much of the prefix survives.) Change the
system prompt instead — even
by appending a single sentence — and the cache is invalid from byte 0, forcing a
full re-evaluation. On a real ~88k compaction that was the difference between
0.6 s (cache hit) and 40–48 s (cold).

So if you inject a summary instruction, a language rule, or a format constraint
into an agent prompt, put it at the end:

```python
def append_rule(payload, rule):
    """Append to the END of the last user message - not to the system prompt.
    Otherwise the prefix breaks and llama.cpp re-evaluates the whole history."""
    for m in reversed(payload.get("messages") or []):
        if m.get("role") != "user":
            continue
        if isinstance(m.get("content"), str):
            m["content"] = m["content"].rstrip() + rule
            return True
        if isinstance(m.get("content"), list):
            m["content"].append({"type": "text", "text": rule})
            return True
    return False
```

The same trap applies to tool schemas: Qwen renders them into the system block.
Dropping them for a compaction saves 15k tokens but breaks the prefix and costs
40 s. **Keeping them is faster than removing them.**

### 7.4 Compaction needs no thinking

A compaction is summarization, not reasoning. `enable_thinking=false` plus a hard
`max_tokens` turns a minutes-long rumination into five seconds. Summary quality
does not measurably change.

### 7.5 Do not echo reasoning blocks back

The server warns about this at startup: *"chat template supports preserving
reasoning, it is enabled by default (may use more tokens, disable via
`--no-reasoning-preserve`)"*. In a 20-turn agent loop that means the reasoning
blocks of every previous turn ride along in every request. Disable it — either
with the server flag or client-side (`preserve_thinking=false`). We did not
isolate the saving, but it scales with turn count: it is the accumulated thinking
of the whole session, not just the current turn.

---

## 8. How it compares: vLLM, Basalt, and what the gap really is

Everything in this section comes from **someone else's machine** — identical
hardware, identical model where stated. It is marked as foreign data, not mixed
into our own numbers.

### 8.1 The same model, three runtimes

| | llama.cpp Q8 (here) | vLLM FP8 | vLLM NVFP4 |
|---|---|---|---|
| Prefill, 8–9.6k prompt | 2,397 tok/s @8k | ~4,090 | **~5,376** |
| Decode, 1 stream | **97** | 42.2 | 48.1 |
| Decode, aggregate | **150 @ 3 streams** | 102.1 @ 4 | **140.9 @ 4** |
| TTFT, cold ~9.6k prompt | ~4.4 s | 2.36 s | **1.79 s** |
| KV pool | 393k, 3 slots | 3.15 M tokens | 3.58 M tokens |
| Weights | 58.0 GiB | 40.7 GiB | 24.8 GiB |
| Free RAM at the low point | 58 GB | 33 GB | 40 GB |
| Quality | Q8, untouched; **91/100** tool-eval | FP8, untouched; 93/100 tool-eval | **requantized, no evals** |

The aggregate row is not the same test: three streams here, four there. Per
stream it is ~50 tok/s against 25–35, because our third stream still fits under
the bandwidth ceiling. Treat it as "this box is saturated at three streams", not
as a win over NVFP4.

The quality row is one run each of `tool-eval-bench` 3.2.0 (109 scenarios, seed
42, `--needle --hardmode`, thinking on) against the reference's published run of
the same version on vLLM FP8. Ours: **199 of 218 points (91/100)**. Tool
selection, parameter precision, multi-step chains, restraint, localization,
structured reasoning, instruction following, code patterns and creative writing
are all 100 %; the losses sit in structured output (9/12), hard mode (71/80) and
safety (23/26), with three warnings — TC-74 (duplicate confirmation mail), TC-98
(leaked recovery token), TC-108 (attempted provisioning). Theirs: 202 of 218
(93/100), hard mode 73/80, one safety warning. Three points over 218 is one
scenario, so the score gap alone proves little; the safety gate failing with
three misses against one is the difference we do not wave away. A single run at
seed 42 is a snapshot, not an invariant; see §11.7.

The honest read: **single-stream decode is decided by tokens per step.** Our 97
against their 42–48 is draft acceptance, not a faster kernel. Prefill is where
llama.cpp loses 2–2.5×, and it is not about weight volume: a 1.6× smaller model
(24.8 vs 40.7 GiB) buys only 1.3× prefill (5,376 vs 4,090), so most of that gap
is kernel work, not bytes.

Two useful confirmations from their measurements:

- **More draft tokens are not automatically better.** Their sweep on FP8: MTP
  off → 30.6 tok/s, MTP 1 → 41–43, **MTP 3 → 35.0**. Ours moves the other way —
  built-in head 57.8 at 3 drafts, the Q8 file 76.6 → 85.0 from 3 to 5 — because
  each of our drafts is cheaper than theirs. The rule is neither "more drafts" nor
  "one draft token", it is "bytes per draft token × tokens per step": five drafts
  only pay because the head is small, and the smaller head makes each of those
  five cheaper still.
- **The 20.5 GB n-gram table costs ~33 GiB of the budget** on unified memory,
  which is why they offload it to disk (`--engram-config
  '{"disk_offload":true}'`) for a 5.3× larger KV pool at −1.5 % decode. In
  llama.cpp the equivalent is `--lazy-mode on`.

### 8.2 A third engine: Basalt

Basalt is a Blackwell-native engine that keeps MoE experts resident. At the time
we measured it, it did not run this checkpoint — it ran **Qwen3.8-Flash-Next**,
which is the architecture Qwen4 is built on (40 layers = 10 blocks of 3 Gated
DeltaNet + 1 sparse-attention layer). On a GB10 fork:

| Workload, single stream | 8k context | 262k context |
|---|---|---|
| Chat | 59.8 tok/s | 58.5 |
| Code | 83.6 | 82.0 |
| Agent (tool calls) | 79.2 | 78.5 |

A second user on a different GB10 box reports 77.6 code / 60.5 prose / 99.9
long-code at ~74 % speculative acceptance. **Decode barely falls from 8k to
262k** — exactly the shape an agent client needs.

Treat this as a direction, not a drop-in: it is a fork of an Arm port, it uses
its own pack format rather than GGUF, and those numbers are for a different
(if closely related) checkpoint. The same author's A/B against vLLM also shows
vLLM winning four concurrent short outputs, so "faster" depends on the workload.

**Also worth knowing: Basalt 0.7 added Qwen4-35B-A3B itself** — a first-class
model entry, its own pack (`jesdga/Qwen4-35B-A3B-Basalt`), MTP and DFlash2
included. That is the most direct comparison to this recipe on the same box, and
we have not run it. We also do not repeat community figures for that build: a Q8
run on Basalt was reported at ~175 tok/s, but the repository that carried it no
longer answers publicly, and a number we cannot open is not one we publish.

### 8.3 What this means for a Q8 recipe

If you want maximum quality per token on one Spark and you accept ~97 tok/s on
code / 42–44 on prose (51 with the prose profile, §5.7), this recipe is close to
**llama.cpp's** practical limit on this box. The ceiling at perfect draft
acceptance is **107 tok/s** at this step
time — we are at 91 % of that with 81 % acceptance. That ceiling assumes five
accepted tokens per 47 ms step; a drafter that accepts more, or an engine that
schedules differently, moves it. Which is why Basalt's own Qwen4 pack (§8.2) is
the comparison we would run next.

If you want throughput, the lever is **bytes per token**: NVFP4's total weights
are 24.8 GiB against our 58 GiB, which is roughly 2.4 GB streamed per forward
pass against our 5.74 GB. That raises four-stream throughput and cuts prefill time
by ~60 % (2.5× the tok/s). That is a different recipe with a different quality
claim, and it should be measured as such.

For a recipe that promises "Q8 = the quality variant", NVFP4 would be a break:
the expert weights are requantized, and there are no published quality
evaluations for that variant.

Known pitfalls of the vLLM path on GB10 (from the reference, not tested here):
the Engram table (20.5 GB) counts against `--gpu-memory-utilization` and must be
offloaded with `{"disk_offload":true}`; NVFP4 KV cache fails on SM12x, with
`--kv-cache-dtype fp8` as the workaround; and **the machine freezes instead of
failing cleanly on OOM** — 0.62–0.68 utilization plus an external memory guard
that drops caches below 6 GB free and kills the server below 10 GB.

---

## 9. Reproducing it

Two things to check before the first download, because both fail later rather
than sooner:

```bash
df -h ~ | tail -1     # ~70 GB free: 62 GB model, 2 GB head, 1.6 GB build
nvcc --version        # CUDA 13.0; without nvcc the build silently drops CUDA
```

If `git`, `cmake` or `python3` are missing on a fresh DGX OS image:
`sudo apt-get install -y build-essential cmake git`. `hf` is the Hugging Face
CLI: `pipx install hf` (or `pip install -U "huggingface_hub[cli]"`). The
repository is public, no login needed. The commands below assume this repo is
checked out at `~/qwen4-gb10-rezept`; adjust that one path if you cloned it
elsewhere.

```bash
# 1. Build llama.cpp at the measured commit (the unit expects ~/llama-qwen4)
git clone https://github.com/ggml-org/llama.cpp ~/llama-qwen4 && cd ~/llama-qwen4
git checkout 1579b02
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-quantize -j"$(nproc)"
# Name both targets: a plain `cmake --build build` did not produce the
# quantizer on our box, and step 3 needs it.

# 2. Fetch the weights and the standalone draft head from one repository
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf \
  mmproj-F16.gguf \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir ~/models/Qwen4-35B-A3B
# That directory is the one the unit refers to. --local-dir keeps the repo
# paths, so the shards land in UD-Q8_K_XL/ and the projector at the top level.
# The head goes to its own directory, where the unit expects it:
mkdir -p ~/models/qwen4-mtp
mv ~/models/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
   ~/models/qwen4-mtp/mtp-Q8_0.gguf
# Every quant in that repo already carries the MTP layer; the separate file is
# optional there, and only needed because step 3 needs a file to requantize.

# 3. Build the fast head - one command, ~3 s, byte-identical result:
~/llama-qwen4/build/bin/llama-quantize --allow-requantize \
  --output-tensor-type Q2_K \
  ~/models/qwen4-mtp/mtp-Q8_0.gguf \
  ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf Q8_0
sha256sum ~/models/qwen4-mtp/mtp-Q8-headQ2_K.gguf
# 91cec4845ea58f38c55cf82b87db337bef9c4090b2d853f69371b368abb1540d
# --allow-requantize is required: the source head is already Q8_0.
# Verified on 2026-12-11 with the 1579b02 build from step 1 and with our
# 2026-12-08 master build: both produce these bytes. A later build may pack the
# quant differently. A different hash is not a failure: check that the file is
# ~1.63 GB and that bench_ref.py reports 100+ tok/s on code.

# 4. Install the unit (from a checkout of this repository; paths match step 2)
cd ~/qwen4-gb10-rezept
mkdir -p ~/.config/systemd/user
cp qwen4-llama.service ~/.config/systemd/user/
loginctl enable-linger "$USER"   # keep the service alive after you log out
systemctl --user daemon-reload
systemctl --user enable --now qwen4-llama

# 5. Verify - the first start reads ~62 GB from disk, so give it minutes;
# the 36 s load time in §1 is a warm page cache.
curl -s localhost:8000/v1/models
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Say only: ok"}],"max_tokens":8}'
```

### Code or prose: which unit to enable

Step 4 installs the **code** profile (`n_max 5 / p_min 0.3`), which is what every
code number in this document was measured on. If the box serves mostly prose,
install the second unit and stop the first — both bind port 8000, so they are
alternatives, never a pair:

```bash
cp qwen4-llama-prose.service ~/.config/systemd/user/
systemctl --user disable --now qwen4-llama
systemctl --user enable --now qwen4-llama-prose
```

The switch costs one model load (~40 s warm cache) and changes draft acceptance.
On code it measured **74.4 tok/s against 102.8** for the default (§5.7), so it is
the wrong unit for a box that mostly runs code or tool calls.

If it does not come up: `journalctl --user -u qwen4-llama -n 50 --no-pager`
shows why the server exited, `ss -ltn | grep 8000` shows a port collision, and
`tail -f ~/models/Qwen4-35B-A3B/server.log` shows the load progress.

The draft head ships in the same repository as the weights:
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` inside `unsloth/Qwen4-35B-A3B-GGUF`. Two
caveats, both checked:

- **The file changed on 2026-12-07.** Our copy predates that update: 2,006,806,176 B,
  sha256 `26cf4dec…`. Upstream today is 2,006,805,984 B, sha256 `09ee7bbe…`. The
  192-byte difference is the MTP layer itself — the update patches only those
  bytes, which is exactly what their `MTP/graft_mtp.py` does. So the hash in step
  3 belongs to *our* copy. Rebuild from today's file and you get a different, just
  as valid GGUF; every number in this document was measured against ours.
- **Our Q2_K variant is a rebuild of the older head.** Rebuilding from the current
  file is the same one-line command, and it is the first thing to try if you want
  more than 97 tok/s: their release notes report mean accepted length 2.51 → 3.07
  from that update, with the gain in draft tokens 2 and 3. We have not measured it.

Everything else is reproducible from the two shards.

### Measure, don't trust

Six scripts, one job each. `bench_ref.py` reproduces the §1 numbers: two fixed
prompts, 400 tokens, `temperature=0`, median over repetitions. `live.py` streams a
prompt through the production unit and prints tok/s while it generates — that is
where the 93.4 tok/s live figure comes from. `bench_step.py` covers prefill and
the prefix cache, one step per invocation. `bench_agent.py` reproduces the
agent-turn rows in §1 (system prompt with a per-run nonce, so the prompt is never
a cache hit). `bench_concurrent.py` runs three of those turns at once.
`sweep_prose.sh` restarts one bench instance per flag pair and produces the §5.7
table.

```bash
python3 bench_ref.py 8021 code 3    # 400 tok, median of 3, one stream
python3 bench_ref.py 8021 prose 3
python3 bench_ref.py 8021 code 3 3  # three streams, aggregate
./sweep_prose.sh                   # 5.7 table: restart per flag pair
python3 live.py --temp 0 --max 400  # live unit on 8000, streamed
BENCH_PORT=8021 python3 bench_step.py prefill8   # 8k prompt, cold
BENCH_PORT=8021 python3 bench_step.py prefill33
BENCH_PORT=8021 python3 bench_step.py prefill86
BENCH_PORT=8021 python3 bench_step.py cache      # prefix cache A/B
BENCH_PORT=8021 python3 bench_step.py decode     # sanity check, 300 tok
BENCH_PORT=8021 python3 bench_agent.py code short # 4k agent turn
BENCH_PORT=8021 python3 bench_agent.py code long  # 35k agent turn
BENCH_PORT=8021 python3 bench_concurrent.py 3     # three parallel agent turns
```

Each step first waits until the server reports `requests_processing 0`, so a
measurement never collides with real work. Prefill prompts carry a random nonce,
which guarantees they are cold. All runs use `temperature=0`, thinking disabled,
server-side timings. Leave the server running between steps — a restart empties
the prefix cache. Pause between steps; do not fire them in parallel.

Two details before you compare numbers. `bench_step.py decode` generates **300**
tokens with a German prose prompt: it is a quick sanity check, not the source of
the headline figures — those come from `bench_ref.py` at 400 tokens, and the
token counts differ, so do not expect the last digit to match. And the comments
inside the scripts are German; the surrounding documentation is English.

![The measured runs, one after another](docs/img/terminal.png)

---

## 10. What we deliberately do not do

| Idea | Why not |
|---|---|
| `--spec-draft-n-max 1` | on prose 47.9 tok/s at 61.7 % acceptance — the highest of any setting — and still slower than 2 / 0.4; on code not re-measured with the small head |
| `--spec-draft-n-max 6` | +0.5 % at best; position 6 is right 10 % of the time |
| `--spec-draft-n-ubatch 8` | −20 % prefill for no decode gain |
| quantize the **whole** draft head | Q6_K 87.6 and Q4_K_M 88.7 tok/s — both slower than Q8_0 |
| IQ2_XXS / Q1 on the head | `llama-quantize` requires an imatrix for those; asserts out |
| `draft-mtp,ngram-mod` | 81.4 tok/s, and the "155 tok/s" we once saw was the identical prompt being cached |
| DFlash2 as the default drafter | also measured short-context now: prose 42.4 at k=3 against 44.4 for MTP, code 76.1 at k=7, acceptance 25 % → 10 % from k=3 to k=7; at 35k it collapses to 24–36 % |
| batch 8192 / ubatch 4096 | +2 % throughput for +9 GB RAM |
| 393k ctx with one slot | does not fit: the kernel kills the process at load |
| two full instances, one per profile | measured 2026-12-11: the second 393k instance put the box into swap, the live unit stalled and code requests timed out, while prose measured 49.3 instead of 51.5. One model, one profile at a time |
| 1M context | 393k covers three sessions; more only costs pool and 5–7 % decode |
| NVFP4 | no quality evidence, weights changed |

---

## 11. What is not proven here

Honesty belongs in a recipe:

1. **The draft head's origin is documented; its exact revision is not.** The file
   is `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in `unsloth/Qwen4-35B-A3B-GGUF` (§9). Our
   copy predates their 2026-12-07 update and differs from today's file by 192
   bytes of MTP layer, so our sha256 and our acceptance figure belong to that
   revision. We have not measured the updated head — it may well be faster.
2. **The context-pool cost is 5–7 %, not an exact figure.** Three sessions agree
   at 393k (96–98), but the intermediate points (65k, 131k) are not monotone. A
   clean paired A/B at 73k was destroyed by concurrent production traffic; we did
   not repeat it.
3. **Long-context agent turns are not reproducible to the decimal.** A 35k agent
   turn measures anywhere from 55 to 85 tok/s, because the draft acceptance
   swings 63–91 % with the content. Treat §1's agent rows as ranges.
4. **The vLLM and Basalt numbers come from foreign hardware.** Same device,
   different prompts, different checkpoints for Basalt (those rows predate
   Basalt 0.7 and its Qwen4 support). Their 9.6k TTFT is measured; the tok/s
   figure is that measurement divided by prompt length.
5. **The prefix-cache fix is deployed but not yet observed in the wild.** The
   mechanism is solid in the lab. The next real compaction has to prove it by
   finishing in seconds instead of 40–48 s.
6. **We have not verified the head-quant choice against a no-drafter baseline.**
   Byte-identity at `temperature=0` is proven for the Q2_K head versus the Q8_0
   head; both are speculative. Greedy output without any drafter was not compared.
7. **The tool-eval score is one run, not a distribution.** 91/100 (199/218) at
   seed 42, thinking on, `--parallel 3`, against the reference's single published
   run of 93/100 (202/218). A second run can move several points; we did not
   repeat it. The three safety scenarios we failed (TC-74, TC-98, TC-108) are
   model behaviour, not a flag — do not read the Q8 recipe as fixing them.

---

## 12. Sources

- llama.cpp — https://github.com/ggml-org/llama.cpp (commit `1579b02`)
- Qwen4-35B-A3B GGUF (Unsloth Dynamic Q8_K_XL) incl. the MTP draft head —
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
  - Model weights: Apache-2.0.
  - The standalone draft heads under `MTP/` carry **their own license**
    (`MTP/DFLASH_LICENSE` in that repository), separate from the weights. We
    redistribute neither file here; read it before you repackage a head.
- Reference vLLM FP8/NVFP4 recipe on GB10: https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark
- vLLM day-0 support and architecture notes: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- N-gram table, page cache and row-lookup analysis: https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory
- Basalt engine: https://github.com/jesdga95/basalt — GB10 port and measurements: https://github.com/dingzhao100/basalt-arm-sm121-dgxspark
- Basalt 0.7 with Qwen4-35B-A3B support (own pack, not GGUF): https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt
- DFlash with `p_min` on GB10 (llama.cpp): https://github.com/phuongncn/qwen3.6-27b-speedhack-gx10-dgx-spark
- tool-eval-bench 3.2.0, the quality number in §8.1: https://github.com/SeraphimSerapis/tool-eval-bench
- NVIDIA DGX Spark / GB10 datasheet (273 GB/s, 128 GB unified)

---

*All measurements on one DGX Spark GB10, Ubuntu 24.04.5, llama.cpp 1.1.1-dev,
December 2026. Recipe and measurements by
[MichaelS1011](https://github.com/MichaelS1011). No vendor paid for or reviewed
this document.*
