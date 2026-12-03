# Changelog

## 2.0.0

- Added HolyQuant Q8 KV caching in native TempleOS, on by default when SSE2 is available. F64 attention remains available via `/kv f64` and is the fallback on unsupported CPUs. Changing KV modes resets the context. The shipped model and tokenizer are unchanged.
- Added x86-64 SIMD projection and fused kernels, with CPU feature detection and scalar fallback. Long-context attention can split a head across two workers and still visits every cached position.
- Changed console output from per-character writes to escaped token writes. In the matched native run, the fast path reached 10,442 sampled tokens/s short and 5,801 after a 1,920-token prefill with console output on. See [settings and all four results](NATIVE.md).
- Added short and long `/bench` modes, with or without console output. Benchmarks use their own cache, history and RNG rather than overwriting the chat session.
- Chat keeps context across turns. Chat and `/god` draw from Terry's original timer-fed `GodBits` routine; `/god` uses a separate context and `/bench` stays fixed-seed.
- Added checkpoint and tokenizer file validation and a transparent native startup banner.
- Organized the source by role and added [Simplified Chinese documentation](README.zh-CN.md). This changelog covers the native TempleOS build; the Linux port and browser demo are on separate branches.

## Initial native release

- Released the HolyC implementation for TempleOS V5.03: native pretraining, YaRN extension to 2,048 tokens, supervised fine-tuning, and interactive inference.
- Included the trained checkpoint, byte-level BPE tokenizer, and [training instructions](TRAINING.md).
