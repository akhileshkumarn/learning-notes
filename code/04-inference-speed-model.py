# Prefill and decode speed from bandwidth and math speed, as derived in
# notes/10-inference-prefill-decode-kv-cache-memory.md
# Run: python3 code/04-inference-speed-model.py


def speeds(P, b, B, F, n_prompt, n_out, kv_bytes=0):
    T_load = (P * b + kv_bytes) / B          # bytes / bandwidth (no n: weights load once per pass)
    T_math_one = 2 * P / F                   # 2P operations per token / operations per second
    T_prefill = max(P * b / B, n_prompt * T_math_one)
    T_decode = max(T_load, T_math_one)       # n = 1
    total = T_prefill + (n_out - 1) * T_decode
    return n_prompt / T_prefill, 1 / T_decode, total


# Worked example: 1B parameters, 16-bit, B = 50 GB/s, 100-token prompt, CPU vs NPU
for name, F in [("CPU", 100e9), ("NPU", 400e9)]:
    prefill, decode, _ = speeds(1e9, 2, 50e9, F, 100, 1)
    print(name, round(prefill, 1), round(decode, 1))
# CPU 50.0 25.0
# NPU 200.0 25.0

# Worked problem: 1.5B parameters, B = 60 GB/s, F = 600 billion ops/s,
# 200-token prompt, 300-token reply, KV cache at its largest (500 tokens)
kv = 2 * 28 * 256 * 2 * 500
for name, b in [("16-bit", 2), ("4-bit", 0.5)]:
    prefill, decode, total = speeds(1.5e9, b, 60e9, 600e9, 200, 300)
    _, decode_kv, _ = speeds(1.5e9, b, 60e9, 600e9, 200, 300, kv)
    print(name, round(prefill, 1), round(decode, 1), round(decode_kv, 1), round(total, 2))
# 16-bit 200.0 20.0 19.9 15.95
# 4-bit 200.0 80.0 78.5 4.74
