# Long-horizon GPU canaries and short-control reproducibility

**2026-11-29 13:22 Eastern.** E1 and E4 canary jobs 30966116/30966115
finished successfully, each producing all five branch endpoints and 26
unique measured rich-evidence NPZs. The initial continuation code blocked
next-wave submission on an overly strict 5e-5 nats/token repeat-loss gate.
This is a self-imposed numerical tolerance, not an agreed scientific criterion.

## Original vs repeated StarCoderData AdamW→AdamW, seed 42/1

Signed differences (new minus original), nats/token, at exact anchor LR.

| E | Horizon | Δ D0 NLL / forgetting | Δ D1 NLL | Δ learning |
|---:|---:|---:|---:|---:|
| 1 | 60 | +0.000577 | +0.001212 | −0.001212 |
| 1 | 240 | −0.005338 | +0.000171 | −0.000171 |
| 1 | 960 | +0.004661 | −0.000260 | +0.000260 |
| 4 | 60 | +0.001894 | −0.002319 | +0.002319 |
| 4 | 240 | +0.013596 | +0.000406 | −0.000406 |
| 4 | 960 | +0.000518 | −0.000091 | +0.000091 |

Independent read-only review confirmed identical model hashes, actual model
configuration, D0/D1 evaluation identities and data, training file maps,
paired batch fingerprints, FT cell identity, warmup 8, decay and checkpoint
schedules. The base loss baselines agree. The only configuration differences
are the output/manifest paths, branch/main-length syntax and explicit rather
than ratio-derived warmup. E1 replay is structurally zero. Loss differences
already occur at step 2, before any branch splits, consistent with run-to-run
GPU numerical variation (not evidence of a branch replay bug). The earlier
[E8 long-main control report](starcoderdata_long_main_report.md) documented
maximum same-seed forgetting discrepancies of 0.02931/0.01685/0.03886 at
60/240/960, respectively. The larger E4 240 difference should still be noted
relative to the original FT-seed SD (~0.0045). No specific numerical kernel
cause has been established.

## Recovery

The canary validation now strictly checks resolved scientific configurations,
identities, schedules, fingerprints, finite losses and base baselines. It
records signed loss, learning, forgetting and replay differences for every
repeat rather than requiring bitwise GPU reproducibility. Original short
runs remain authoritative. Retain all repeated controls separately, investigate
large systematic discrepancies, and do not pool the repeats as extra seeds.
All ten new canary histories independently verified online (digest, exact
checkpoint steps and final summary). Resume the two existing coordinators
with the reviewed check change; their completed canaries will be reused.
