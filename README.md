# TinyASR loop experiments

Does **looping** (running part of the encoder more than once) improve [TinyASR](https://github.com/dkaraush/tinyasr) — Telegram Messenger's small Zipformer/TDT speech-recognition family?

This repo is the complete record of an attempt to find out: the experiments, the numbers, what failed, what the 2026 literature says, and the recipe we would try next. Everything was run against the public `en-es-it-pt` float32 checkpoint of [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) with a PyTorch port of the model.

**TL;DR**

- The TinyASR encoder has no depth signal and a single-pass weight contract. Looping a stack at inference time — for free, on the pretrained model — always **degrades** WER: 6.57% → 6.96% at best, empty output at worst.
- Fine-tuning the loop (14 recipes: loop-only, LoRA / full joiner, multilingual, SpecAugment, a CTC head, own RNN-T loss) always **degrades** the greedy RNN-T WER of the pretrained model: 9.58% → 13.4–40.9%.
- The fine-tuned loop **lowers** the RNN-T loss (98.7 → 73.8 on normalised targets) while **raising** greedy WER everywhere — test (9.58 → 16.69), train (8.40 → 20.65), noisy 10 dB (16.27 → 26.50). So it is not overfitting; the training objective and greedy decoding disagree about what the loop is doing.
- No gain was found. The published gains come from a post-training recipe with per-pass depth conditioning, anchored blends, per-pass supervision, CTC checkpoints and an uncertainty gate — see [§7](#7-the-recipe-the-2026-literature-recommends).
- Diagnostics that are reusable: the loop is an exact identity at initialisation (pass1 == loop == 9.58%); batch vs single-utterance logits agree to 1e-6; `torchaudio.functional.rnnt_loss` matched none of 16 index-convention variants of a brute-force DP; a vectorised standard DP loss (`logcumsumexp`) is included and is exact against brute force.

---

## Table of contents

1. [The model](#1-the-model)
2. [Evaluation protocol](#2-evaluation-protocol)
3. [Experiments](#3-experiments)
4. [What failed](#4-what-failed)
5. [What worked / was validated](#5-what-worked--was-validated)
6. [Why looping fails on the pretrained TinyASR](#6-why-looping-fails-on-the-pretrained-tinyasr)
7. [The recipe the 2026 literature recommends](#7-the-recipe-the-2026-literature-recommends)
8. [Reproducing](#8-reproducing)
9. [Repository layout](#9-repository-layout)
10. [Papers](#10-papers)
11. [License and attribution](#11-license-and-attribution)

---

## 1. The model

TinyASR (Apache-2.0, https://github.com/dkaraush/tinyasr) ships quantised INT4 Zipformer models for 75 languages. Checkpoint used here: `checkpoints/float32/en-es-it-pt/` (float32, 251.6 MB) — one shared encoder + TDT decoder + joiner over 4 languages.

Facts that matter for looping (from the config and the Rust runtime):

| item | value |
|---|---|
| encoder | Zipformer `v9a`: 6 stacks, downsampling factors `1,2,4,8,4,2`, encoder dims `192/256/384/512/384/256`, feedforward dims `512/768/1024/1536/1024/768`, layers `2/2/3/3/3/2` |
| encoder output | mix of the last stack plus extra channels of earlier wider stacks (`_get_full_dim_output`), then output subsampling ×2 |
| decoder | TDT: LSTM, `decoder_dim=512`, `context=2` |
| joiner | `joiner_dim=512`, feed-forward |
| vocab | 4128 = 32 shared tokens + 4 languages × 1024 (language `k` block) — **blank = 0** |
| streaming | `chunk=16`, `left_context=128`, causal |
| fbank | 80 mel, 25 ms window, 10 ms shift, Kaldi `fbank` |

The encoder already is a U-Net with a kind of "structural loop": stacks go down and up in resolution, and the final vector concatenates slices of all stacks. Every stack is written for exactly **one** pass at a fixed scale — nothing in it knows "which pass" it is on. That matters in §6.

The PyTorch port used by all scripts lives in the HF repo under [`train/zipformer_v9a/`](https://huggingface.co/TelegramMessenger/TinyASR/tree/main/train/zipformer_v9a): `zipformer.py`, `scaling.py`, `subsampling.py`, `encoder_interface.py`, `decoder.py`, `joiner.py`. Small k2/icefall shims for the swish (`swoosh_l` / `swoosh_r`) are added at the top of `loop_probe.py` (the naive `exp/log` form overflows in fp16; the stable softplus form is used).

The loop operator itself (`loop_probe.py`):

```
x0 = input of the chosen stack            (untouched)
x1 = stack(x0)                              pass 1, frozen weights
x2in = x0 + gate * (x1 - x0)                InputGate (per-channel vector, zero-init)
x2 = lora-copy-of-stack(x2in)               pass 2 (a deepcopy of the stack with LoRA r=8; base frozen)
x2 = gamma * x2 + beta                      FiLM on the pass-2 output (gamma init 1, beta init 0)
lam = sigmoid(loop.lam)                     scalar, init 0 -> lam = 0.5
B   = (1 - lam) * x1 + lam * x2             anchored blend of pass 1 / pass 2
x   = B + eta * (d1 - d2)                   d = torch.diff(x) along time; eta init 0
```

At initialisation (`gate=0, gamma=1, beta=0, lam=0(sigmoid=0.5), eta=0`) `x2 == x1`, the blend is the identity and the model output equals the untrained `pass1` output exactly. Trainable parameters: 262,658 (LoRA + gate/gamma/beta/lam/eta) for the loop-only runs.

Two more encoder families exist in the release: zipformer `v9a` (the one used for the fine-tuning runs) and zapformer `v10` (`train/zapformer_v10/`, delta-adding stacks with per-stack `input_scale` / `residual_scales`). Both were used for the inference-only tables below.

## 2. Evaluation protocol

- Data: **FLEURS** `en_us` test split. Fine-tuning runs and the noise test use the first **80** utterances (fixed, reproducible); the inference-only beam-4 tables used ~40 clips per language (2 languages for v9a 6-language packs = 239 clips, 120 clips for the v10 pack).
- Features: Kaldi fbank (`loop_probe.fbank`) at 16 kHz, identical to the Rust runtime.
- Decode: greedy RNN-T (TDT) with the original decoder and joiner, blank=0, max 10 symbols per frame, context 2 — the same loop as `src/model.rs` in the reference implementation. The joiner logits are **masked to the language block**: shared ids `0..31` plus the 1024 ids of the active language (`lang_id=0` for English → `0..1055`). Without this mask the decode mixes language blocks and WER jumps to ~47%.
- Metric: WER and CER over `norm_text` (lowercase, non-alphanumerics → space, collapsed). The tokeniser for the fine-tuning runs is the official per-language SentencePiece from the checkpoint (`tokenizer/{en,es,it,pt}/tokenizer.model`, 1024 pieces), targets are `raw_transcription` (case + punctuation) from FLEURS.
- Noise test: additive white Gaussian noise at a given SNR, computed against the utterance power, seed 0.

## 3. Experiments

### 3.1 Inference-only looping (no training)

Loop a stack K=2 times at inference time on the pretrained model (blend fraction α as in `B=(1-α)E1+αE2`) — zero extra parameters, zero training.

zipformer v9a pack (en-es-it-pt + fr-de, 6 languages, n=239 clips, beam 4):

| config | WER % |
|---|---|
| baseline K=1 | **6.57** |
| loop K=2 stack 3 (whole stack) | 6.96 |
| loop K=2 stack 3 (layers only) | 7.36 |
| loop K=2 stack 3, α=0.5 / 0.25 / 0.1 | 6.66 / 7.14 / 8.26 |
| K=2 sweep stacks 0..5 | 7.57 · 7.67 · 11.80 · **6.96** · 7.06 · 18.95 |

zapformer v10 pack (hu-fi-et, n=120 clips, beam 4):

| config | WER % |
|---|---|
| baseline K=1 | **12.02** |
| loop stack 2 K=2 (whole stack / layers only) | 50.42 / 31.34 |
| loop stack 3 K=2 (whole stack / layers only) | **100 (empty output)** / 100 |

Sampling noise with 40 clips/language is about ±0.5–1 pp, so the only "improvement" (en 8.68→8.33, fr 8.95→8.42 with stack 3 K=2) is noise-sized.

### 3.2 Fine-tuning the loop (RNN-T)

Frozen: embedding, encoder, language embedding, decoder, joiner (unless stated). Trained: the loop on stack **4** (0-indexed) of the en-es-it-pt v9a encoder — LoRA (r=8) on a deepcopy of the stack, plus the InputGate/FiLM/blend scalars. Loss: RNN-T on the loop output `l2` and on the pass-1 output `l1`:

```
loss = 0.25 * l1 + 0.75 * l2 + 0.5 * relu(l2 - l1.detach())
```

with 1500–3000 steps, batch 4, FLEURS train (`ntrain=2400` unless stated), AdamW, grad clip 1.0. All runs evaluate WER **after** a full training recipe on the 80-clip fixed test set.

| run | recipe | trainable | final WER (loop) | notes |
|---|---|---|---|---|
| — | pretrained baseline | — | **9.58** | CER 4.66 |
| rnnt13 | loop-only, lr 1e-4, cased targets | 262,658 | 14.69 | 1500 steps |
| rnnt11 | loop-only, lr 3e-5 | 262,658 | 13.57 | |
| rnnt10 | loop-only, lr 2e-4 | 262,658 | 14.45 | |
| rnnt12 | loop-only, lr 1e-4, 4 languages (9600 utts) | 262,658 | 16.69 | eval en |
| rnnt5 | loop + LoRA joiner, warmup+cosine, 3000 steps | 316,162 | **15.86** (pass1 16.63) | loop beats its own pass1, both far above 9.58 |
| rnnt3/4 | loop + joiner+decoder full fine-tune | 5,023,266 | 20.92 / 19.27 | pass1 23.03 / 16.27 — training wrecks the head |
| rnnt7–9b | joiner LoRA **only** (diagnostic: loss on pass1, loop frozen) | 316,162* | pass1 11.69 | 9.58 → 14.75 → 11.69 (with SpecAugment 11.69) |
| rnnt6 | loop + LoRA joiner (early stop at step 500) | 316,162 | 16.04 (pass1 17.51) | |
| rnnt1 | loop-only, warm start from CTC probe checkpoint | 262,658 | 17.63 | init was 47.06 (from CTC probe) |
| rnnt14 | loop-only, lr 1e-4, **own DP RNN-T loss** | 262,658 | 37.37 | 9.34 @250 → 19.51 @500 → 26.73 @750 → 33.08 @1000 → 40.89 @1250 → 37.37 @1500 (empty decode) |

\* the count includes the loop parameters which are frozen in solo-head mode.

Two recipes that produced useful signposts:

- **CTC probe** (`loop_probe.py`, 8000 steps, new CTC head on top, loop weights trained): loop WER 39.8% vs pass1 82.8%. Here the CTC head is randomly initialised, so the first pass is handicapped (75% of the loss weight went to the loop path) — not comparable to the RNN-T numbers, but shows the loop can learn *something* with a fresh head.
- **Noise, SNR 10 dB** (`tdt_eval.py --snr 10`): pass1 **16.27%** vs loop **26.50%** with the rnnt12 checkpoint. The loop is not "rescued" by noise either.

### 3.3 Diagnostics

- **Identity at init**: pass1 == loop == 9.58% (CER 4.66). The loop code path is correct.
- **Batching**: single-utterance vs batched logits differ by ≤ 1e-6.
- **Loss vs WER, same checkpoint (rnnt12)** — normalised targets (what that run trained on): pass1 loss **98.67** → loop loss **73.81** (−25%). On cased targets: 175.28 → 175.31 (flat). Yet greedy WER: test 9.58 → **16.69**, train (first 40 clips, 92% seen in training) 8.40 → **20.65**, SNR 10 dB 16.27 → **26.50**. The loop loss went down while the decode got worse everywhere — not overfitting.
- **`torchaudio.functional.rnnt_loss` convention**: brute-force DP on random tensors (T=5, U=2, V=5) gives 10.87 for torchaudio vs 9.97 for the closest of 16 index-convention variants (blank row `t-1`/`t`, token row `t-1`/`t`/`min(t,T-1)`, column `u`/`u-1`); none matched. See `diagnostics/chk_rnnt*.py`.
- **Own RNN-T DP loss** (`own_loss_test.py`): standard forward algorithm, vectorised over time with `torch.logcumsumexp`:

  ```
  alpha[t,u] = lse( alpha[t-1,u] + blank_logp[t-1,u],
                    alpha[t,u-1] + label_logp[min(t,T-1),u-1,y[u-1]] )
  ```

  Checked against a scalar brute-force implementation: difference 0.0 on three random shapes. 0.4 s/step on a T4. Training with it (`rnnt14`) degrades faster than with `torchaudio` and ends by collapsing to blank output — so the loss convention was not the problem.
- **Train-split WER** (same rnnt12 checkpoint): pass1 8.40% vs loop 20.65% on 40 FLEURS-train clips.

## 4. What failed

- Looping a stack at inference time (both encoder families, all stacks, α-blends, whole stack or layers only).
- Fine-tuning the loop with the published-ingredient recipe as far as we implemented it: InputGate anchor, FiLM on pass 2, anchored blend with temporal difference, 1/4 + 3/4 per-pass loss, stop-grad improvement penalty.
- LoRA on the joiner (loop + head-LoRA gets 15.86 but its own pass1 is 16.63 — the head itself was damaged).
- Full fine-tune of the joiner/decoder with the loop.
- Multilingual fine-tuning (9600 utts, 4 languages).
- SpecAugment light.
- A new CTC head on a frozen encoder.
- A different (standard, vectorised) RNN-T loss implementation.
- Any learning rate tried (3e-5 … 2e-4), with the best result at 250 steps (9.34% — 0.24 pp, noise-sized) before diverging.
- Noise (SNR 10 dB) as a place where the loop might pay off.

## 5. What worked / was validated

- The PyTorch port of the encoder + TDT decoder + joiner (safetensors → `Zipformer2`, `Conv2dSubsampling`, `Decoder`, `Joiner`), with k2 `swoosh_l/r` shims and a numerically stable softplus form.
- The identity at init (`gate=0, gamma=1, beta=0, lam=0, eta=0` gives exactly pass1).
- Language-block logit masking + per-language SentencePiece detokenisation: the only way to get sensible greedy WER from the float checkpoint (47.8% → 9.58%).
- Batching equivalence (1e-6).
- `tdt_eval.py`: the real WER/CER measurement of `pass1` vs `loop`, with optional `--snr`, `--split train`, `--ntest`.
- `own_loss_test.py`: a correct, vectorised DP RNN-T loss (difference 0.0 vs brute force).
- `loss_check.py`: the diagnostic that showed the loss/WER mismatch (and that normalised vs cased targets give different answers — use normalised when matching what a run trained on).
- The 1/4+3/4 two-pass loss `0.25*l1 + 0.75*l2 + 0.5*relu(l2 - l1.detach())` and gradient diagnostics (`gn`, `|gate|`, `lam`, `eta`, loss samples) printed every 10 steps.

## 6. Why looping fails on the pretrained TinyASR

- **Two encoder families, same problem.** v9a (zipformer): a stack downsamples (weighted sum of `ds` frames with softmax weights), runs its layers (2 self-attention + 2 conv + 3 FF + bypasses), upsamples by repetition, and finishes with `bypass(orig, up, combine) = orig + (x − orig)·scale` per channel. Applying a stack twice is re-applying a **contraction towards its input**, not adding depth; the last stack alone gives 18.95% for that reason.
- v10 (zapformer): a stack projects, runs causal layers, projects back, and **adds a delta** to `x_full` with per-layer `input_scale` and `residual_scales`. Repeating a delta calibrated for a different scale overflows or collapses (empty output).
- **No depth signal.** The weights never see a "pass number" (no FiLM, no clock embedding, no loop-aware keys, no per-pass LoRA), and the blend α just scales a perturbation the model was never trained to accept.
- **The encoder is already a U-Net with its own "structural loop"**; the output mixing slices of all stacks makes the scale of every stack load-bearing.
- In fine-tuning, the same lack of structure shows up differently: the loop **does** decrease the RNN-T loss (the model fits the new pass-2 outputs) but the greedy decode disagrees (WER worse on train, test and noise alike; rnnt14 ends in blank collapse). The objective is being improved in a direction the decode cannot use. Task 2026 papers avoid this with per-pass supervision, CTC checkpoints and an uncertainty gate.

## 7. The recipe the 2026 literature recommends

Common ingredients across LARM (2606.04678), DCA+Looping (2612.39586), LoopRes (2611.31094), Post-Training Loops (2612.36244), ReDAPT (2612.44397), How to Loop Your Transformer (2610.40325), DeltaLoop (2612.22671), HelixLoop (2612.24497) — none of which we implemented completely:

1. **Depth conditioning** — FiLM/clock embedding per pass (LARM), per-pass LoRA (How to Loop / DCA), loop-aware keys (LoopRes), or a Loop Transition Block (HelixLoop). Without it the model cannot tell pass 1 from pass 2.
2. **Anchor to the original input + small learned correction** — InputGate `x0 + g⊙(out1−x0)` (Post-Training Loops/ReDAPT), or the anchored blend from DCA: `B = (1−λ)E1 + λẼ2`, `E = B + η(Δ_t E1 − Δ_t Ẽ2)` with λ, η learned.
3. **Per-pass supervision** — loss on every pass with weights 1/4 and 3/4 plus a stop-grad penalty `max(0, ℓ_k − stopgrad(ℓ_{k−1}))` (DCA), or sparse CTC checkpoints every c=4 loops (LARM; dense c=1 or final-only hurts).
4. **Uncertainty gate** — only repeat pass 2 when the model is uncertain (CTC auxiliary head, threshold τ) (DCA). On the 8 pretrained ASR models in DCA, looping gives −0.14 to −2.66 pp in 6/8, and −2.72 pp on average at 5 dB noise.
5. **Write/residual control** — repeated passes produce aligned updates → norm spikes / directional collapse (DeltaLoop); window W of the last loops (LoopRes).

Concrete targets if someone runs this next:

- **Stack to loop**: v9a `stack 3` (ds=8, 512 dim, 3 layers) or v10 `stack 2` (ds=4, 512 dim, 12 layers, the big one).
- **Post-train only** the target block + the new parameters; everything else frozen. DCA used ~245–317 h of audio; 1 GPU, 1–3 days by the post-training papers' account.
- **Expected gain**: < 1–2 pp clean WER on a model already trained on YODAS v3; more in noise / far-field (DCA: −2.72 pp at 5 dB).
- **Cost**: the loop repeats the stack in the same streaming chunk (chunk 16 → 2 frames at ds 8); INT4 weights are reused, 0 MB extra, ≈ +1× the target stack (~10–20% of the encoder).

## 8. Reproducing

### Requirements

```
python >= 3.10
torch, torchaudio        (2.x; a T4-class GPU makes the fine-tune runs take minutes)
safetensors, numpy, soundfile
datasets                 (for google/fleurs)
sentencepiece            (only for rntt_probe.py / tdt_eval.py detok)
```

### Getting model + port

```bash
BASE=https://huggingface.co/TelegramMessenger/TinyASR/resolve/main
CKPT=$BASE/checkpoints/float32/en-es-it-pt
mkdir tinyasr && cd tinyasr

# checkpoint
curl -LO $CKPT/config.json
curl -LO $CKPT/model.safetensors
curl -LO $CKPT/tokens.json
for L in en es it pt; do
  mkdir -p tok_$L
  curl -L -o tok_$L/tokenizer.model $CKPT/tokenizer/$L/tokenizer.model
done
# rntt_probe.py / tdt_eval.py look for ./tok_en.model, tok_es.model, ...
# (copy or symlink the 4 files to the script directory as tok_<lang>.model)

# PyTorch encoder / decoder / joiner port
for f in zipformer.py scaling.py subsampling.py encoder_interface.py decoder.py joiner.py; do
  curl -LO $BASE/train/zipformer_v9a/$f
done
```

Then copy the scripts of this repo next to those files (the scripts `sys.path.insert(HERE)` and load `model.safetensors`, `config.json`, `tokens.json`, `tok_*.model` from their own directory).

### Commands

Greedy RNN-T WER of `pass1` vs `loop` for a checkpoint (the main measurement):

```bash
# checkpoint saved by rntt_probe.py is loop_ckpt.pt (key "loop")
python tdt_eval.py --ckpt loop_ckpt.pt --stack 4 --ntest 80               # clean
python tdt_eval.py --ckpt loop_ckpt.pt --stack 4 --snr 10                # SNR 10 dB
python tdt_eval.py --ckpt loop_ckpt.pt --stack 4 --split train --ntest 40
```

Fine-tuning the loop (RNN-T), the default recipe of the runs above:

```bash
python rntt_probe.py --steps 1500 --eval-every 250 --lr 1e-4
# options: --head (full joiner/decoder), --head-lora, --solo-head,
#          --specaug, --warmup 100 --min-lr-ratio 0.03,
#          --langs en_us,es_419,it_it,pt_br, --own-loss, --init ckpt
```

CTC probe (frozen encoder, LoRA loop, fresh CTC head):

```bash
python loop_probe.py --steps 500 --eval-every 100 --lr 5e-4
python loop_probe.py --smoke              # random tensors, no data
```

Diagnostics:

```bash
python loss_check.py          # loss for pass1 vs a loop checkpoint on 10 FLEURS-train utts
python own_loss_test.py       # vectorised DP loss vs brute force (must print diff 0.0)
python diagnostics/chk_batch.py       # batched vs single logits (1e-6)
python diagnostics/chk_rnnt.py       # torchaudio rnnt_loss vs brute-force DP
```

Note on `torchaudio` for `rntt_probe.py`: the script calls
`torchaudio.functional.rnnt_loss(..., fused_log_softmax=True)`. With `--own-loss` the vectorised DP in the script is used instead.

## 9. Repository layout

```
loop_probe.py            inference/CTC probe: PyTorch port build, loop operator, CTC training loop
loop_probe.ipynb         minimal quickstart notebook (download + smoke + 500-step CTC run)
rntt_probe.py            RNN-T fine-tuning probe: loop vs frozen decoder/joiner, WER eval
tdt_eval.py              greedy RNN-T decode, WER/CER, --snr, --split
loss_check.py            loss-vs-WER diagnostic on FLEURS-train utts
own_loss_test.py         vectorised standard DP RNN-T loss + brute-force checker
diagnostics/
  chk_batch.py           batched vs single-utterance logits
  chk_rnnt.py            torchaudio rnnt_loss vs brute force (first attempt)
  chk_rnnt2..4.py        more index-convention variants (none matched)
results/
  logs/                  raw training/eval logs of the listed runs (rnnt1/3/4/5/10..14,
                         td-noise, td-train, loss-check normalised/cased)
```

## 10. Papers

- **LARM** — arXiv [2606.04678](https://arxiv.org/abs/2606.04678): looped transformer encoder for ASR, sparse CTC checkpoints, FiLM depth conditioning, clock embedding.
- **DCA + Looping** — arXiv [2612.39586](https://arxiv.org/abs/2612.39586): looping pretrained ASR encoders, anchored blend, per-pass loss with stop-grad penalty, uncertainty gate, 8 models incl. a transducer.
- **LoopRes** — arXiv [2611.31094](https://arxiv.org/abs/2611.31094): attention residuals across loops, loop-aware keys, window W.
- **Post-Training Loops** — arXiv [2612.36244](https://arxiv.org/abs/2612.36244) — only the shared block + a gate are trained, InputGate.
- **ReDAPT** — arXiv [2612.44397](https://arxiv.org/abs/2612.44397) — post-training loops on pretrained models.
- **How to Loop Your Transformer** — arXiv [2610.40325](https://arxiv.org/abs/2610.40325): when looping saturates/reverses, per-loop LoRA.
- **DeltaLoop** — arXiv [2612.22671](https://arxiv.org/abs/2612.22671): aligned updates → norm spikes, write control.
- **HelixLoop** — arXiv [2612.24497](https://arxiv.org/abs/2612.24497): Loop Transition Block.
- **U-Loop** — arXiv [2612.41726](https://arxiv.org/abs/2612.41726): non-uniform per-iteration loops (training-free).
- **Survey** — arXiv [2612.21644](https://arxiv.org/abs/2612.21644): what looping helps with.
- **TinyASR** — https://github.com/dkaraush/tinyasr · https://huggingface.co/TelegramMessenger/TinyASR

## 11. License and attribution

- This repository's probe scripts and notes: MIT (see `LICENSE`).
- The model and the PyTorch port files (`zipformer.py`, `scaling.py`, `subsampling.py`, `encoder_interface.py`, `decoder.py`, `joiner.py`) come from [TinyASR](https://github.com/dkaraush/tinyasr) / k2-fsa icefall and are Apache-2.0. They are not vendored here — the instructions download them from the TinyASR Hugging Face repo.
- FLEURS: CC-BY-4.0 (Google).
