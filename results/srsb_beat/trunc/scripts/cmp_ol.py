import json, re
from fsrs_benchmark.srsb import compare as C, grade_target as GT
a = C.load_rows("results/srsb_beat/trunc/online_1047.jsonl"); b = C.load_rows("results/srsb_beat/trunc/online_600.jsonl")
ga = C.load_rows("results/srsb_beat/sweep_a_l63_side.jsonl"); gb = C.load_rows("results/srsb_beat/trunc/gbdt_600.jsonl")
print("online 600-1047 all100", GT.paired_boot(a, b))
print("online 600-1047 8051-8100", GT.paired_boot({u:a[u] for u in a if u>8050}, {u:b[u] for u in b if u>8050}))
print("gbdt 600-1047", GT.paired_boot(ga, gb))
for f in ["online_1047", "online_600"]:
    t = open(f"results/srsb_beat/trunc/{f}.log").read()
    m = re.findall(r'"(chosen|selected|best)[^"]*":\s*"?([^,\n]+)', t)
    w = re.search(r'"8001-8100":\s*\{\s*"GBDT":\s*\{[^}]*"weighted":\s*([0-9.]+)[^}]*\},\s*"online":\s*\{[^}]*"weighted":\s*([0-9.]+)', t)
    print(f, m[:4], "GBDT/online weighted:", w.groups() if w else None)
