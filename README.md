# int-llm

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017355)

Copyright (c) 2026 Nenad Mićić — Apache-2.0

**End-to-end MicroGPT training and TinyLlama-1.1B inference in pure-integer C.** Both use Q16.48 fixed-point arithmetic.

`gpt_int` trains a 14,272-parameter character model from scratch. It runs the forward and backward passes, updates the weights with Adam, and samples from the trained model. On x86-64 and Arm hosts, 5,000 training steps produced byte-identical training output and the same 115,576-byte checkpoint. [Training records](validation/cpu/README.md) · [Pretrained fine-tuning on Phi-3-mini (3.82B)](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md)

`llama_int` runs the pretrained TinyLlama-1.1B-Chat checkpoint on 64-bit CPUs and can read integer `.mgw` weights directly. Across four prompts, greedy decoding matched the floating-point reference on all 80 tested tokens. [TinyLlama verification run](validation/cpu/X86_64_AMD_ZEN4/results/2026-07-30-x86-amd-zen4-tinyllama.txt)

The C implementation provides a **reproducible reference** for quantization, numerical drift, and regression testing. The fixed-point math produced the same hash on x86-64 and Arm hosts and on microcontrollers down to the 8-bit AVR. Run `make regression` to check the native and portable arithmetic backends against that hash. [Arithmetic test value](tests/determinism_golden.txt)

> **Original CUDA benchmarks.** FP16 matched all 80 tested tokens, per-tensor INT8 matched 29, and FP8 matched 36. The exact Q16.48 matrix multiplication kernels used INT64 on CUDA cores. [GPU results and timings](gpu/README.md)

[Article on the original integer implementation](https://huggingface.co/blog/nmicic/int-llm)

`fp_math.h` no longer requires `__int128`: it now carries two interchangeable wide-math backends — native `__int128` where the compiler has it, and a portable two-limb software backend (C99 + 64-bit integers only) everywhere else — Cortex-M, RV32, Xtensa, ARMv6, even 8-bit AVR — computing the **same bits**. This was matured in the [astro-nav-int](https://github.com/nmicic/astro-nav-int) sibling project and folded back here. `make determinism` and `make determinism-portable` both reproduce the committed golden hash, `gpt_int` training on a 2014 Raspberry Pi 1 B+ (32-bit ARMv6, no `__int128`) is byte-identical to the same run on a 64-bit host, and the train-big/run-small loop closes on microcontrollers: train on a laptop (`./gpt_int --save model.mgw`), run inference-only from the same weight file on a $5 RP2040 — byte-for-byte the same samples (see [`validation/cpu/`](validation/cpu/)). `llama_int` still uses raw `__int128` accumulators directly and remains 64-bit-only for now.

- `gpt_int`: integer-only Q16.48 character GPT — trains **and** samples from a small downloaded names dataset; `--save`/`--load model.mgw` round-trips the trained weights as pure integers
- `gpt_float`: float32 baseline (for comparison)
- `llama_int`: integer-only Llama-family inference (TinyLlama-1.1B), CPU, dynamic `config.json`

The design rule is strict: machine-native representation stays in the core, and human-readable interpretation happens only at the boundary.

## Why Q16.48? Why build an oracle first?

Q16.48 stores multiples of 2⁻⁴⁸ in a signed 64-bit integer. A source weight can be represented exactly when it lies on that grid and fits in range. The integer runtime fixes the order of operations and how each result rounds. Another implementation of those operations can check each output bit against the C reference. Floating-point inference has its own rounding rules, even when both paths start with identical weight values.

The precision ladder used this reference to check smaller weight formats. Mixed F11/F12 two-byte weights matched the original TinyLlama model on 632 of 632 tested greedy choices across 32 prompts. A separate MicroGPT study measures how rounding the parameters, gradients and Adam moments during training affects held-out loss. [TinyLlama precision results](https://github.com/nmicic/int-llm-precision-ladder/blob/7cc4b9400185b9774a59c3228ab4c8af60ee770b/TINYLLAMA_RESULTS.md) · [MicroGPT training-state results](https://github.com/nmicic/int-llm-q16-16/blob/85669c563fc11a4a115509f54489223c671584ca/RESULTS.md)

If you only want the math, [`fp_math.h`](fp_math.h) is a self-contained, dependency-free Q16.48 integer math library (sqrt, exp, log, sin/cos via CORDIC, sigmoid, SiLU, deterministic PRNG) — see [`FP_MATH.md`](FP_MATH.md).

## Quick Start

Needs only a C99/C11 compiler with 64-bit integers — `__int128` is used when available, otherwise the portable two-limb backend kicks in automatically. Two exceptions still use `__int128` directly and need a 64-bit host: `llama_int` and the `fp_test` self-test — so on a compiler without `__int128`, build targets individually (`make gpt_int fp_determinism`) rather than `make all`. The integer paths have no dependencies — no math library.

### 1. 30 seconds — train a tiny GPT in pure integer

```bash
make input gpt_int && ./gpt_int
```

`make input` downloads Karpathy's public makemore names dataset into `input.txt` if it is missing. The repo does not ship a training corpus. The tiny demo then trains a small character-level GPT and samples from it — **all in Q16.48 fixed point, zero floating point**, in a couple of seconds. Once `input.txt` exists, this path is pure C with no model download.

### 2. Run an open LLM (TinyLlama-1.1B) integer-only

```bash
# a. Download TinyLlama-1.1B in HuggingFace format (~2.2 GB safetensors)
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --local-dir models/tinyllama

# b. Build the integer Llama engine
make llama_int

# c. Generate text — integer-only inference (greedy)
./llama_int models/tinyllama --generate --prompt "What is the capital of France?" --max-new-tokens 16
```

`--prompt` uses the C-native tokenizer included in the repository when `models/tinyllama/tokenizer.json` is present in the model directory. The Hugging Face download includes that file. The fallback uses a Python bridge and `transformers`. The default CPU mode streams one layer at a time (about 0.2 tokens/s on a desktop CPU). Use `--cache-layers` to hold all weights in RAM for a faster run.

The repo does not ship TinyLlama or other downloaded checkpoint weights; those remain under their upstream licenses. The only committed weights are the 115,576-byte [`model.mgw`](model.mgw) tiny-GPT demo model, trained from the public names dataset — also published with a full model card on the Hugging Face Hub at [huggingface.co/nmicic/int-llm](https://huggingface.co/nmicic/int-llm).

### 3. Convert TinyLlama to integer weights and run inference

```bash
# Translate every TinyLlama tensor into Q16.48 integers — one all-integer weight file
./llama_int models/tinyllama --export-native models/tinyllama.mgw

# Run inference straight from the integer weights — no float weight re-conversion at load
./llama_int models/tinyllama.mgw --native --generate --prompt "What is the capital of France?" --max-new-tokens 16

# (Optional) prove the all-integer-weight run still matches the float reference, token-for-token
./llama_int models/tinyllama.mgw --native --ref-dir models/tinyllama --verify
```

The `.mgw` file is the entire model as a flat array of `int64_t` Q16.48 values — the original float weights never reappear in the model loader or compute path. `--native` mmaps it (all layers resident, faster); `--native-stream` reads layers on demand for low-RAM machines. This is the "fully integer, weights and all" version of the demo: no floating-point weights or arithmetic in the model core.
Version 1 is intentionally host-native-endian; its header carries an endian
tag so a file from the opposite byte order is rejected rather than misread.

### 4. (Optional) Verify the integer output matches the float reference, token-for-token

```bash
./llama_int models/tinyllama --dump-reference > gen_ref.py
python3 gen_ref.py            # writes models/tinyllama/reference_tokens.txt (needs torch + transformers)
./llama_int models/tinyllama --verify --cache-layers    # expect: 80/80 tokens match
```

### 5. (Optional) The reproducibility hook

```bash
make test            # fp_math.h unit tests
make determinism     # cross-machine bit-exact hash — identical across the recorded targets
```

`make determinism` hashes the raw integer outputs of the core math over a fixed input grid and compares against a committed golden. Matching the golden is the project's reproducibility gate; it has been checked on every platform recorded under [`validation/cpu/`](validation/cpu/), as well as arm64/clang.

---

## How it works

Everything in the compute core is `int64_t` in **Q16.48** fixed point: 16 integer bits and 48 fractional bits, with either native `__int128` or portable two-limb intermediates for full-precision multiply/divide. The integer compute core has no `float`, no `double`, and no `libm` dependency; floating point only appears at boundaries such as source-weight conversion, profiling/display, CLI argument conversion, and reference comparisons. Square root, exp, log, sin/cos, sigmoid and SiLU are all hand-rolled in `fp_math.h` (CORDIC, Newton, dyadic refinement).

> **The hidden gem:** `fp_math.h` is a self-contained, dependency-free integer math library that stands on its own — it's the seed the whole project grew from. If you want to lift just the math, start with **[`FP_MATH.md`](FP_MATH.md)** (full API reference) and the [`viz/`](viz/) gallery that shows e, π, √2 and `e^(iπ)+1=0` being computed in pure integers.

The design rule is one line: **machine-native representation stays in the core, human-readable interpretation happens only at the boundary.** For `llama_int` that boundary is the tokenizer; for `gpt_int` it's the few `printf`s that turn fixed-point back into decimal for display.

The Llama pipeline:

```text
prompt text
  -> tokenizer (tokenizer.h, or hf_tokenizer_bridge.py fallback)
  -> token ids
  -> llama_int integer core:
       embeddings -> N transformer layers (RMSNorm, GQA attention with RoPE,
       SwiGLU MLP, residuals) -> final norm -> lm_head logits -> next token
  -> generated token ids
  -> tokenizer -> decoded text
```

Weights load from a standard Hugging Face directory (`config.json` + safetensors). Tensors are converted from their source dtype (float16 / bfloat16) into Q16.48 at load time. Source values on the Q16.48 grid are preserved exactly within its range. Loading is **streaming by default** (one layer converted, used, freed — keeps memory small on a laptop) or `--cache-layers` (all layers resident, faster). For GQA models like TinyLlama the KV-cache is sized by `num_kv_heads` (4), not `num_heads` (32).

## What's proven — and what isn't

**Proven:**

- A real Llama-family checkpoint (TinyLlama-1.1B-Chat) runs end-to-end through a pure-integer inference core, prompt text to decoded text.
- The integer output matches the float reference **token-for-token** (80/80 across the benchmark prompts) under greedy decoding.
- The core fixed-point math is **bit-exact on the tested platforms**: the `make determinism` hash is identical on x86_64/gcc (AMD and Intel), arm64/clang, aarch64/gcc (Raspberry Pi 5), 32-bit ARMv6 Linux, and eight bare-metal microcontroller boards in nine ISA-mode configurations across four ISA families (ARM Cortex-M, RISC-V, Xtensa, 8-bit AVR — the Pico 2 is tested in both its ARM and RISC-V modes) — see [`validation/cpu/`](validation/cpu/). This is the headline property — deterministic bits, demonstrated by a gate rather than asserted.
- A separate QEMU user-mode matrix extends the compiler/ABI check to 12 emulated Linux configurations across 10 ISA families, including 32-bit and big-endian targets — see [`validation/qemu/`](validation/qemu/). These are supplementary emulation results, kept separate from the real-hardware count.
- The tiny character GPT (`gpt_int`) both **trains and samples** entirely in integer arithmetic after downloading the small public names dataset.

**Not proven (and not claimed):**

- Competitive CPU throughput. The [hardware records](validation/cpu/README.md) give timings for the tested machines and loading modes.
- No float-quality parity beyond the verified prompts; no production chat-quality evaluation.
- Larger models / longer contexts than the TinyLlama proof target aren't validated here.
- The `.mgw` loaders perform basic format and tensor-shape checks but are **not hardened against adversarial files** — `--load` / `--native` expect a trusted file: the committed `model.mgw`, one you trained, or one you exported yourself.

> Aside: along the way we explored a geometric sign-code pre-filter for attention (a machine-native shortcut for the score computation). On this workload it gave no measurable benefit and is omitted from this artifact. The honest result is "didn't help here," kept out so the code that ships is only the code that earns its place.

## GPU results: integer paths parked as negative-or-mixed (`gpu/`)

> [!NOTE]
> **9 December 2026** — For incremental updates on integer GPU inference, please see the new repository [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference).

The CUDA side-branch is kept as measured negative evidence, separate from the
main build:

| GPU path | Measured result | Why it is parked |
|---|---|---|
| FP16 full decode | **80/80**, 333–334 tok/s | Correct and fast, but floating point — off-thesis |
| INT8, per-tensor absmax | **29/80**, 220 tok/s | Lossy **and slower** than FP16 |
| FP8 E4M3 | **36/80**, 394 tok/s | Faster, but floating point and lossy |
| Exact Q16.48 / INT64 kernels | No tensor-core path; could not close the gap at decode shapes | Exact, but not competitive |
| INT32 Q16.16 vs FP32, CUDA cores only | Performance parity at M=1 | Matched equal-width kernels were memory-system-limited; no arithmetic-only integer advantage |

The hardware is optimized for FP16/BF16/INT8/FP8 tensor cores, while exact
Q16.48 falls back to CUDA cores. The faster formats therefore give up the
exactness this project requires, and the exact format gives up the fast
hardware path. CUDA-graph and fair CUDA-core tests looked for a win at the
margins but did not change that conclusion.

The directory needs `nvcc` + an NVIDIA GPU, is not wired into `make all`, and
remains a reproducible lab notebook. See [`gpu/README.md`](gpu/README.md) for
the kernels, measurements, methodology, and limits.

On an RTX 5090, the follow-up fixed-point runner took a median 253.34 ms on Qwen2.5-7B-Instruct with 64 prompt tokens and 32 decode steps. PyTorch BF16 took 364.97 ms. With 256 prompt tokens and eight decode steps, the medians were 117.95 ms for integer and 113.05 ms for BF16. [CPU and CUDA benchmarks](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md)

## Validated on real hardware (`validation/cpu/`)

The determinism gate and the tiny GPT are not just "portable in theory" — both have
been run on real silicon, with results recorded in [`validation/cpu/`](validation/cpu/)
(one folder per target, harness + raw captured transcript). Two checks per target:

- **determinism** — the target evaluates the full `fp_determinism` grid on the
  portable backend and must reproduce the committed golden hash `c0d933ea340452ec`.
- **microgpt inference** — the laptop-trained [`model.mgw`](model.mgw) (115,576 bytes,
  committed) is baked into flash; the firmware loads it zero-copy (`mgpt_load_mem`,
  weights stay in memory-mapped flash, never RAM) and must reproduce the training
  host's 20 sampled names **byte-for-byte**, PRNG stream included.

Every 32-bit MCU target passed both checks. The 8-bit Mega 2560 runs the
determinism gate only — microgpt's ~13 KB of inference state exceeds its
8 KB SRAM:

| target | ISA | determinism | 20 samples |
|---|---|---|---|
| XIAO RP2040 (Cortex-M0+ @ 133 MHz) | Armv6-M | 10.9 s | 6.7 s |
| Raspberry Pi Pico 2 (RP2350, ARM mode, Cortex-M33) | Armv8-M | 4.1 s | 3.1 s |
| Raspberry Pi Pico 2 (RP2350, RISC-V mode, Hazard3) | rv32imac | 5.4 s | 3.8 s |
| ESP32-C6 | rv32imac | 5.6 s | 2.0 s |
| Heltec V3 (ESP32-S3, LX7 @ 240 MHz) | Xtensa | 3.9 s | 1.1 s |
| LILYGO T-Beam (ESP32, LX6 @ 240 MHz) | Xtensa | 4.2 s | 2.6 s |
| XIAO nRF52840 (Cortex-M4F @ 64 MHz) | Armv7E-M | 13.9 s | 3.4 s |
| Arduino MKR Zero (SAMD21, Cortex-M0+ @ 48 MHz) | Armv6-M | 37.2 s | 26.4 s |
| Arduino Mega 2560 (ATmega2560, 8-bit AVR @ 16 MHz) | AVR | 747.9 s | n/a — 8 KB RAM |
| Raspberry Pi 1 B+ (ARMv6, 32-bit Linux) | ARMv6 | 0.7 s | 0.2 s |
| Raspberry Pi 5 Model B 16 GB (Cortex-A76, Linux, gcc) | aarch64 | native + portable | byte-identical |
| Apple M3 MacBook Air (macOS, clang; CPU only) | arm64 | native + portable | byte-identical |
| AMD Ryzen 7 7700 (Linux, gcc) | x86-64 | native + portable | byte-identical |
| Intel Core i7-7700 (Linux, gcc) | x86-64 | native + portable | byte-identical |

Same die, two ISAs: the Pico 2 reproduces the identical output in both its ARM
and RISC-V boot modes (two separate firmware builds, one chip). The MKR Zero is
the smallest 32-bit part in the fleet — 256 KB flash / 32 KB SRAM — and holds
code plus the whole 115 KB weight file in 50.9% of its flash; its SRAM can't
even fit the determinism input grid, so that target reads the grid from flash
(`-DFP_DET_EXTERNAL_GRID`). The Mega 2560 pushes the same claim to 8-bit: an
ATmega2560 with no 64-bit registers at all — every wide operation synthesized
from 8-bit ALU instructions, the grid read from program memory via `__flash` —
reproduces the identical 64-bit hash in 800 bytes of RAM. The four Linux
rows go further and rerun the **full 5000-step training**: the AMD, Intel,
ARMv6 Pi 1, and aarch64 Pi 5 hosts each reproduce the committed `model.mgw`
byte-for-byte (as does the arm64 macOS host that trained it). The Pi 5 also
loads an 8.2 GiB native TinyLlama `.mgw` from its normal filesystem via mmap
and passes the full four-prompt float-reference gate, 80/80 tokens, without a
RAM disk. The same final-source TinyLlama gate passes 80/80 on the Apple M3
with low-memory native streaming and on both x86-64 hosts with tmpfs-backed
mmap. The Mac run is CPU-only: the executable links only `libSystem`. It uses
no Metal, Accelerate, Core ML, or other GPU API, and the Apple GPU was not
used. The harness conventions follow
astro-nav-int's hardware test records; `validation/cpu/HOWTO.md` covers host
setup, flashing quirks, and how a run is provenance-stamped (host pin,
firmware/source SHA-256, monitor transcript).

Using the same F12 checkpoint, the C reference and a physical ULX3S ECP5-12F produced the same 417 bytes across 122 sampled positions. [FPGA UART captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md)

## Supplementary QEMU portability matrix (`validation/qemu/`)

An opt-in Linux runner cross-compiles the determinism gate and tiny-GPT
inference loader as static binaries, then executes them under QEMU user mode.
All 12 tested ABI/endian configurations reproduce the golden hash with both
the compiler-selected and forced-portable backends. The six little-endian
targets (PowerPC64LE, RISC-V 64, MIPS64EL, Alpha, i686, and SuperH-4) also
reproduce the exact 20-sample output. The six big-endian targets (s390x,
PowerPC64, SPARC64, MIPS64, PA-RISC, and Motorola 68k) correctly reject the
native-endian little-endian `.mgw` rather than misreading it.
All eight 64-bit targets also build, statically link, and start the full
`llama_int` executable warning-free; the four 32-bit compilers lack the raw
`__int128` support that `llama_int.c` still requires.

This is compiler, ABI, word-size, and serialization coverage—not a substitute
for real hardware, and not a TinyLlama performance benchmark. The reproducible
runner, toolchain list, scope, and sanitized result transcript are in
[`validation/qemu/`](validation/qemu/).

## Build and run

```bash
make all          # gpt_float, gpt_int, llama_int, fp_test, fp_determinism
make test         # fp_math.h unit tests (335)
make determinism  # cross-machine bit-exact hash vs committed golden
make regression   # hard-stop gate: unit tests + determinism
```

Integer targets build with **no `-lm`** — pure integer, no external math dependency. See **Quick Start** above for the TinyLlama generate/verify flow.

## Repo layout

| File | Purpose |
|------|---------|
| `microgpt_int.c` | Integer-only Q16.48 character GPT — trains + samples |
| `microgpt.c` | Float32 baseline (for comparison) |
| `llama_int.c` | Integer-only Llama-family inference (TinyLlama-1.1B) |
| `fp_math.h` | Header-only Q16.48 math library (sqrt, exp, log, sin/cos, sigmoid, SiLU, PRNG) — see [`FP_MATH.md`](FP_MATH.md) |
| `FP_MATH.md` | Full API reference for `fp_math.h` + the "integer lattices → Euler → integer LLM" story |
| `viz/` | Seed visualizations: e, π, √2 and `e^(iπ)+1=0` computed in pure integers (open `viz/index.html`) |
| `fp_determinism.c` | Cross-machine bit-exact determinism gate |
| `fp_test.c` | Unit tests for the fixed-point library |
| `safetensors.h` | Local safetensors loader (shape validation, dtype→Q16.48 conversion) |
| `tokenizer.h` | C-native tokenizer for Hugging Face `tokenizer.json` |
| `hf_tokenizer_bridge.py` | Python tokenizer fallback when the C path can't be used |
| `scripts/download_input.sh` | Downloads the public names dataset into `input.txt` for the tiny GPT demo |
| `model.mgw` | Committed pretrained tiny-GPT weights (Q16.48, 115,576 B) — the reference image for `--load` and the MCU harnesses; mirrored on [Hugging Face](https://huggingface.co/nmicic/int-llm) |
| `validation/cpu/` | Hardware validation records: determinism + inference harnesses and raw transcripts per target |
| `validation/qemu/` | Supplementary cross-architecture QEMU user-mode matrix; 12 ABI/endian configurations |
| `gpu/` | Parked CUDA experiments (FP16/INT benchmarks) — honest null result, not in `make all`; see `gpu/README.md` |

## Acknowledgements

The character-GPT design is inspired by **Andrej Karpathy's** [microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) and guide — a ~200-line Python char GPT using the public makemore names dataset. The C here is an independent from-scratch rebuild, not a port; the baseline config (`N_EMBD=32, N_HEAD=4, N_LAYER=1`, 14,272 params) is the one that pairs cleanly with the integer variant for side-by-side comparison. A leaner speed-tuned variant of the float trainer (sub-20 ms/step) lives in [this gist](https://gist.github.com/nmicic/35316463f3c5e8e9fe8eb599b3842b58).

## Cited by

- Sayed Amir Karim (2026) discusses the integer C runtime in section 10 and cites this repository as reference 9. [Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence](https://arxiv.org/html/2611.13730v1#bib.bib9) · [Doi](https://doi.org/10.48550/arXiv.2611.13730)
- Georgios Feretzakis and Alexandros Papaspyridis (2026) cite this repository as reference 23 in their study of reproducibility in offline retrieval systems. [Signed but Steerable: Measuring and Closing the Text-Vector Integrity Gap in Offline Retrieval-Augmented Generation](https://arxiv.org/html/2611.06498v1#bib.bib23) · [Doi](https://doi.org/10.48550/arXiv.2611.06498)
- Georgios Feretzakis and Alexandros Papaspyridis (2026) cite `int-llm` in section 1 as an example of using integer-only arithmetic to make inference deterministic. [Exact Embedding Verification on an Edge NPU: Measurements and Deployment Constraints](https://arxiv.org/html/2611.37400v1#bib.bib15) · [Doi](https://doi.org/10.48550/arXiv.2611.37400)

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Apache-2.0 © 2026 Nenad Mićić. See [LICENSE](LICENSE).
