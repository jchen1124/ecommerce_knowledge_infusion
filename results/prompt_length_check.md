# Final Prompt-Length Check

Generated: 2026-10-11T22:30:55.304081+00:00

The cached tokenizer was used without loading model weights or generating responses.

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Configured context window: 32,768 tokens

| Representative record | Baseline | Whole guide | Shallow | Semi-deep | Largest / context |
|---|---:|---:|---:|---:|---:|
| validation_smoke_first | 740 | 4,948 | 958 | 1,104 | 15.10% |
| final_ind_longest_input | 1,268 | 5,476 | 1,486 | 1,632 | 16.71% |
| final_ood_longest_input | 1,825 | 6,033 | 2,071 | 2,217 | 18.41% |

Compact serialization removes JSON indentation only; all twenty guide entries and their contents remain in the whole-guide prompt.
