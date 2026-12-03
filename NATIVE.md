# TempleOS 5.03

Q8 weights either way. `/kv` shows what you’re running. `/kv q8` uses HolyQuant (2.19 MiB of KV at 2K); `/kv f64` uses the reference attention (14 MiB). Switching clears the conversation. SSE2 gets Q8 by default.

HolyQuant is approximate. It can change the reply. It still runs all seven layers and reads every cached position.

[TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) inspired HolyQuant. Different design, no code reused.

Chat keeps its context across turns. Terry’s original `GodBits` supplies the timer-fed draw for chat and `/god`. No GodWord in the prompt. `/god` runs on a separate cache.

## Numbers

i7-11800H, `-accel kvm -cpu host -smp 8`, stock TempleOS. Same weights, prompt and sampling settings. Public main is `a5f3fec`.

| `/bench` mode | Public main | HolyQuant Q8 |
| --- | ---: | ---: |
| short, console on | 1,296 | **10,442** |
| short, console off | 1,296 | **10,607** |
| 1,920 prefill, console on | 92 | **5,801** |
| 1,920 prefill, console off | 93 | **5,828** |

Sampled tokens/s. Two boots per build, nine runs per cell per boot. Drop the first run in each cell and take the median of the remaining 16. The timer starts after prefill and prompt. These are native numbers, not browser numbers.

## Run it

Start `holyllama.HC` and check for `HolyQuant Q8 KV` in the banner.

```text
/bench             short, console on
/bench quiet       short, console off
/bench long        1,920 prefill, console on
/bench longquiet   1,920 prefill, console off
```

50 tokens per run. Fixed seed, separate cache. `quiet` skips printing, not sampling.

The SIMD mnemonics are next to the bytes in [`src/x86/SIMD.HC`](src/x86/SIMD.HC). No assembler needed to run it.
