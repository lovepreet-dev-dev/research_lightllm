"""Copy saved results into LaTeX macros (generated/numbers.tex). No statistics are computed here.

Every value is read from a result file written by an HPC job. Text files are read with a pattern that must match
exactly once, so a changed input stops the build instead of silently changing the paper.

  python3 make_numbers.py
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "agrivlm/outputs"
AUDIT = REPO / "journal_memory_updates/results"
M: dict[str, str] = {}


def put(name: str, value, digits: int = 1) -> None:
    if name in M:
        raise SystemExit(f"macro {name} defined twice")
    M[name] = value if isinstance(value, str) else f"{value:.{digits}f}"


def grab(text: str, pattern: str) -> tuple[str, ...]:
    hits = re.findall(pattern, text, flags=re.M)
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} matches (need 1) for: {pattern}")
    return hits[0] if isinstance(hits[0], tuple) else (hits[0],)


def signed(x: float) -> str:
    return f"{'+' if x > 0 else '-' if x < 0 else ''}{abs(x):.1f}"


def interval(ci) -> str:
    return "[" + ", ".join(signed(float(v)) for v in ci) + "]"


NUM = r"([\d.]+)"

# ------------------------------------------------ 1. five folds, three seeds (agrivlm/outputs/f14c)
t = (OUT / "f14c/analysis.txt").read_text()
row = grab(t, rf"folds, memory full\s+novel SFT {NUM} \(n 482\)\s+SFT \+ raw cases {NUM} \(n 482\)\s+SFT \+ candidates "
              rf"{NUM} \(n 482\)\s+CanDx rho=0 {NUM} \(n 482\)\s+CanDx {NUM} \(n 482\)")
for k, v in zip(("newSFT", "newRaw", "newList", "newZero", "newCanDx"), row):
    put(k, v)
row = grab(t, rf"folds, memory photo1 novel SFT {NUM} \(n 482\)\s+SFT \+ raw cases {NUM} \(n 482\)\s+SFT \+ candidates "
              rf"{NUM} \(n 482\)\s+CanDx rho=0 {NUM} \(n 482\)\s+CanDx {NUM} \(n 482\)")
for k, v in zip((None, "oneRaw", "oneList", "oneZero", "oneCanDx"), row):
    if k:
        put(k, v)
row = grab(t, rf"folds, memory seen\s+novel SFT {NUM} \(n 482\)\s+SFT \+ raw cases {NUM} \(n 482\)\s+SFT \+ candidates "
              rf"{NUM} \(n 482\)\s+CanDx rho=0 {NUM} \(n 482\)\s+CanDx {NUM} \(n 482\)")
for k, v in zip((None, "zeroRaw", "zeroList", "zeroZero", "zeroCanDx"), row):
    if k:
        put(k, v)
row = grab(t, rf"folds, memory full\s+seen\s+SFT {NUM} \(n 388\)\s+SFT \+ raw cases {NUM} \(n 388\)\s+SFT \+ candidates "
              rf"{NUM} \(n 388\)\s+CanDx rho=0 {NUM} \(n 388\)\s+CanDx {NUM} \(n 388\)")
for k, v in zip(("famSFT", "famRaw", "famList", "famZero", "famCanDx"), row):
    put(k, v)
for key, name in (("novel_full_primary", "Primary"), ("novel_full_rename", "Rename"), ("novel_photo1_primary", "One"),
                  ("novel_photo1_rename", "OneRename"), ("seen_seen_rename", "FamRename"), ("novel_full_cand", "List"),
                  ("full_vs_raw", "FullRaw")):
    d, lo, hi, p = grab(t, rf"test {key}\s+([+-][\d.]+) pts \[([+-][\d.]+), ([+-][\d.]+)\] p (<?[\d.]+)")
    put("d" + name, signed(float(d))); put("ci" + name, interval((lo, hi))); put("p" + name, p)   # noqa: E702
for key, name in (("SFT", "SFT"), (r"SFT \+ raw cases", "Raw"), (r"SFT \+ candidates", "List"),
                  ("CanDx rho=0", "Zero"), ("CanDx", "CanDx")):
    c, o = grab(t, rf"^  folds novel {key}\s+closed {NUM}\s+open {NUM}")
    put(f"qNewClosed{name}", c); put(f"qNewOpen{name}", o)   # noqa: E702
    c, o = grab(t, rf"^  folds seen  {key}\s+closed {NUM}\s+open {NUM}")
    put(f"qFamClosed{name}", c); put(f"qFamOpen{name}", o)   # noqa: E702
d, p = grab(t, r"test folds novel: CanDx vs SFT: closed [+-][\d.]+ p <?[\d.]+; open ([+-][\d.]+) p (<?[\d.]+)")
put("dQsft", d); put("pQsft", p)   # noqa: E702
d, p = grab(t, r"test folds novel: CanDx vs SFT \+ raw cases: closed [+-][\d.]+ p <?[\d.]+; open ([+-][\d.]+) p (<?[\d.]+)")
put("dQraw", d); put("pQraw", p)   # noqa: E702
r = json.loads(grab(t, r"retrained: (\{.*\})")[0])
put("qRetrainedClosed", r["closed"]); put("qRetrained", r["open"]); put("dRetrained", signed(r["vs_candx_open"]["diff"])); put("pRetrained", r["vs_candx_open"]["p"], 2)   # noqa: E702
r = json.loads(grab(t, r"rename: (\{.*\})")[0])
put("dQrename", signed(r["diff"])); put("pQrename", r["p"], 2)   # noqa: E702
r = json.loads(grab(t, r"types: (\{.*\})")[0])
put("nIdQ", str(r["id_n"]))
put("qOtherRaw", r["SFT + raw cases"]["other"]); put("qOtherCanDx", r["CanDx"]["other"])   # noqa: E702
row = grab(t, rf"full setting test  SFT {NUM}  SFT \+ raw cases {NUM}  SFT \+ candidates {NUM}  CanDx rho=0 {NUM}  "
              rf"CanDx {NUM}  CanDx, no context {NUM}  RAFT {NUM}")
put("fullRaft", row[6]); put("fullCanDx", row[4])   # noqa: E702
put("qFullRaft", grab(t, rf"full RAFT\s+closed {NUM}\s+open {NUM}")[1])
put("qFullCanDx", grab(t, rf"^  full CanDx\s+closed {NUM}\s+open {NUM}")[1])
s = (OUT / "f14c/per_seed_primary.txt").read_text()
for i, name in enumerate("ABC"):
    a, b = grab(s, rf"seed {i}: .*primary diff ([+-][\d.]+).*renaming ([+-][\d.]+)")
    put(f"seedPrim{name}", a); put(f"seedRen{name}", b)   # noqa: E702

# ------------------------------------------------ 2. what a library update changes (journal_memory_updates/results)
A = json.loads((AUDIT / "audit.json").read_text())
D = json.loads((AUDIT / "diagnostics.json").read_text())
R = json.loads((AUDIT / "replay.json").read_text())
S = json.loads((AUDIT / "specificity.json").read_text())


def paired(prefix: str, v: dict) -> None:
    put(prefix + "N", f"{v['n']:,}"); put(prefix + "Before", v["before"]); put(prefix + "After", v["after"])   # noqa: E702
    put(prefix + "Delta", signed(v["delta"])); put(prefix + "CI", interval(v["image_ci"]))   # noqa: E702
    put(prefix + "Lost", str(v["losses"])); put(prefix + "Fixed", str(v["repairs"])); put(prefix + "Prior", f"{v['prior_correct']:,}")   # noqa: E702


paired("uName", A["candx_naming"]); paired("uAlias", A["candx_unique_alias"])   # noqa: E702
paired("uOpen", A["candx_open"]); paired("uClosed", A["candx_closed"])   # noqa: E702
paired("zName", A["candx0_naming"]); paired("zOpen", A["candx0_open"])   # noqa: E702
paired("aName", R["candx_novel_naming"]["6"]); paired("aOpen", R["candx_novel_open"]["6"])   # noqa: E702
put("uNameRate", 100 * A["candx_naming"]["losses"] / A["candx_naming"]["prior_correct"])
put("zNameRate", 100 * A["candx0_naming"]["losses"] / A["candx0_naming"]["prior_correct"])
for key, name in (("changed_first", "First"), ("same_first", "Lower"), ("same_list", "Same")):
    c = D["strata"][key]
    put(f"st{name}N", str(c["appearances"])); put(f"st{name}Prior", str(c["prior_correct"]))   # noqa: E702
    put(f"st{name}Lost", str(c["broken"])); put(f"st{name}Fixed", str(c["repaired"]))   # noqa: E702
    put(f"st{name}Rate", 100 * c["broken"] / c["prior_correct"])
put("stUnchangedTop", str(D["strata"]["same_first"]["broken"] + D["strata"]["same_list"]["broken"]))
for key, name in (("0", "None"), ("1", "Top"), ("3", "Three"), ("6", "All")):
    f, n = R["candx_seen_naming"][key], R["candx_novel_naming"][key]
    put(f"g{name}Fam", f["after"]); put(f"g{name}New", n["after"]); put(f"g{name}Lost", str(f["losses"]))   # noqa: E702
    put(f"g{name}Fixed", str(f["repairs"]))
    put(f"g{name}FamOpen", R["candx_seen_open"][key]["after"]); put(f"g{name}NewOpen", R["candx_novel_open"][key]["after"])   # noqa: E702
put("gTopRate", 100 * R["candx_seen_naming"]["1"]["losses"] / R["candx_seen_naming"]["1"]["prior_correct"])
for key, name in (("seen_naming", "gFam"), ("novel_naming", "gNew"), ("novel_open", "gNewOpen")):
    v = D["first_minus_all"][key]
    put(name + "Delta", signed(v["delta"])); put(name + "CI", interval(v["image_ci"]))   # noqa: E702

# ------------------------------------------------ 3. alternatives, official test photos only
v = D["retrieval"]["novel_memory_minus_candx"]
put("memNew", v["after"]); put("memNewCanDx", v["before"]); put("dMem", signed(v["delta"])); put("ciMem", interval(v["image_ci"]))   # noqa: E702
v = D["retrieval"]["seen_memory_minus_candx"]
put("memFam", v["after"])
v = D["retrieval"]["novel_memory_category"]
put("memExact", v["after"])
v = S["unique_alias_memory_minus_candx"]
put("memAlias", v["after"]); put("memAliasCanDx", v["before"])   # noqa: E702
u = A["update"]
put("ftTest", u["test"]["seq"])   # noqa: E702
put("ftTrainN", str(u["training"]["n"])); put("ftValN", str(u["validation"]["n"])); put("ftTestCanDx", u["test"]["candx"]); put("ftTestBase", u["test"]["base"])   # noqa: E702
v = A["update_test_comparison"]
put("dFt", signed(v["delta"])); put("ciFt", interval(v["image_ci"]))   # noqa: E702
q = D["sequential"]
put("ftBaseFamOpen", q["seen_open_seq_minus_base"]["before"]); put("ftFamOpen", q["seen_open_seq_minus_base"]["after"])   # noqa: E702
put("dFtFamOpen", signed(q["seen_open_seq_minus_base"]["delta"])); put("ciFtFamOpen", interval(q["seen_open_seq_minus_base"]["image_ci"]))   # noqa: E702
put("ftNewOpen", q["novel_open_seq_minus_candx"]["after"]); put("ftNewOpenCanDx", q["novel_open_seq_minus_candx"]["before"])   # noqa: E702
put("ftNewOpenBase", q["novel_open_seq_minus_base"]["before"])
put("dFtNewOpen", signed(q["novel_open_seq_minus_candx"]["delta"])); put("ciFtNewOpen", interval(q["novel_open_seq_minus_candx"]["image_ci"]))   # noqa: E702
put("ftFamOpenCanDx", q["seen_open_seq_minus_candx"]["before"])
e = (OUT / "f14e/analysis.txt").read_text()
put("ftBaseFamName", grab(e, rf"seen  before\s+{NUM} \(n 388\)")[0])
put("ftFamName", grab(e, rf"seen  after\s+{NUM} \(n 388\)")[0])
put("ftFamNameCanDx", grab(e, rf"seen  CanDx\s+{NUM} \(n 388\)")[0])

# ------------------------------------------------ 4. memory-only values, cost, second backbone, judge, earlier run
f = (OUT / "f14/numbers.tex").read_text()
for src, dst in (("dxNovTop", "memAllNew"), ("dxPhotoTop", "memOne"), ("recTopOneNov", "recOne"), ("recTopFiveNov", "recFive"),
                 ("cpuPlain", "cpuPlain"), ("cpuCandx", "cpuCandx"), ("shareEsc", "confEsc")):
    put(dst, grab(f, rf"\\newcommand\{{\\{src}\}}\{{([^}}]*)\}}")[0])
put("cpuEncoder",json.loads((OUT / "f14/bench_cpu.json").read_text())["memory_encoder"]["mean_s"], 2)
judge = json.loads((OUT / "f14_judge/summary.json").read_text())
for model, prefix, expected in (("f14", "jg", 482), ("f14_q3b", "jgQb", 392)):
    scores = judge["naming"][model]["novel"]["acc"]
    for method, suffix in (("SFT + raw cases", "Raw"), ("CanDx", "CanDx")):
        assert scores[method]["n"] == expected
        put(prefix + suffix, scores[method]["acc"])
# The top-name judge row in the Qwen file covers all 482 photos, not the four-fold subset.
put("jgTop", judge["naming"]["f14"]["novel"]["acc"]["Memory top-1"]["acc"])
put("jgAgree", judge["agreement"]["f14"]["agree"])
put("jgKappa", judge["agreement"]["f14"]["kappa"], 2)
put("jgCount", f'{judge["agreement"]["f14"]["n"]:,}')
for test, label in (("primary", "Primary"), ("rename", "Rename")):
    prob = judge["naming"]["f14"]["novel"]["tests"][test]["p"]
    put("jgp" + label, "<0.001" if prob < .001 else f"{prob:.3f}")
b = (OUT / "f14_q3b/analysis/analysis.txt").read_text()
qb = json.loads((OUT / "f14_q3b/analysis/summary.json").read_text())["A_diagnosis"]["folds"]["full"]["novel"]
put("qbImgN", str(qb["CanDx"]["n"]))
put("qbNewCanDx", qb["CanDx"]["acc"])
put("qbNewRaw", qb["SFT + raw cases"]["acc"])
put("qbpPrimary", grab(b, r"test novel_full_primary .*? p (<?[\d.]+) \(n 392")[0])
for method, label in ((r"SFT \+ raw cases", "Raw"), ("CanDx", "CanDx")):
    put("qbOpen" + label, grab(b, rf"^  folds novel {method}\s+closed {NUM}\s+open {NUM}")[1])
put("qbpOpenRaw",grab(b, r"test folds novel: CanDx vs SFT \+ raw cases: .*?open [+-][\d.]+ p (<?[\d.]+)")[0])
put("originalCanDx", grab(s, rf"seed 0: CanDx {NUM}")[0])
put("originalRaw", grab(s, rf"seed 0: CanDx {NUM}  SFT\+raw {NUM}")[1])
put("qbNewList", grab(b, rf"folds, memory full\s+novel SFT .*SFT \+ candidates {NUM} \(n 392\)")[0])
d, p = grab(b, r"test novel_full_cand\s+([+-][\d.]+) pts .* p (<?[\d.]+) \(n 392")
put("qbdList", d); put("qbpList", p)   # noqa: E702
f, n = [grab(b, rf"folds, memory full\s+seen .*{k} {NUM} \(n 308\)")[0] for k in (r"raw cases", r"candidates \d+\.\d+ \(n 308\)\s+CanDx")]
put("qbFamRaw", f); put("qbFamCanDx", n)   # noqa: E702
c = json.loads((OUT / "f14/candidate_stats.json").read_text())
cells = [c[f"fold{k}"]["items"]["full/novel"] for k in range(5)]           # shares weighted by the photos of each fold
total = sum(v["n"] for v in cells)
assert total == 482
put("listHasIt", 100 * sum(v["n"] * v["recall@5"] for v in cells) / total)
put("casesHaveIt", 100 * sum(v["n"] * v["raw_cases_any_own_category"] for v in cells) / total)
assert abs(float(M["listHasIt"]) - float(M["recFive"])) < 0.11
x = (OUT / "f13/analysis_full_run.txt").read_text()
put("oldRaftNew", grab(x, rf"D RAFT \+ full memory\s+novel {NUM}/{NUM}")[1])
put("oldUntrainedNew", grab(x, rf"D SFT \+ full memory\s+novel {NUM}/{NUM}")[1])

# Additional audit checks from archived CPU results. No new sampling or inference.
v = D["retrieval"]["seen_memory_name"]
paired("topKnown", v)
put("uCategoryCI", interval(A["candx_naming"]["category_ci"]))
put("nIncorrectID", str(S["category_vs_name"]["category_0_name_1"]))
put("nExactID", str(S["category_vs_name"]["category_1_name_1"]))
put("nOldHit", str(S["old_name_hits"]))
put("aliasCI", interval(S["unique_alias_memory_minus_candx"]["image_ci"]))
put("nRemoved", str(A["retrieval"]["removed"]))
put("nQuestionPhotos", str(A["candx_open"]["photos"]))
bench = json.loads((OUT / "f14/bench_cpu.json").read_text())
put("cpuFour", bench["cases_4tile"]["mean_s"], 2)
put("cpuFourPlain", bench["plain_4tile"]["mean_s"], 2)
assert A["candx_naming"]["n"] == 97 * 4 * 3 and A["candx_open"]["photos"] == A["candx_closed"]["photos"]
assert A["update"]["test"]["n"] == 97 and A["update"]["training"]["n"] == 327
assert sum(S["category_vs_name"].values()) == 97
assert sum(r["broken"] for r in D["strata"].values()) == A["candx_naming"]["losses"]
assert sum(r["repaired"] for r in D["strata"].values()) == A["candx_naming"]["repairs"]
assert all(abs(float(M[name])-bench[key]["mean_s"]) <= .005
           for name, key in (("cpuPlain","plain_1tile"),("cpuCandx","cases_1tile"),("cpuEncoder","memory_encoder")))
legacy = (OUT / "f14/analysis_final.txt").read_text()
hybrid = json.loads(grab(legacy, r"hybrid_post_hoc: (\{.*\})")[0])
put("hybridOpen", hybrid["open"])
assert abs(hybrid["vs_candx_open"]["b"] - float(M["ftNewOpenCanDx"])) < .051
for seed, letter in enumerate("ABC"):
    before, after = A["strata"][f"candx_naming_seed{seed}"]
    put("fromSeed" + letter, before)
    put("toSeed" + letter, after)
assert all(A["strata"][f"candx_naming_fold{k}"][0] > A["strata"][f"candx_naming_fold{k}"][1] for k in range(5))
out = Path(__file__).parent / "generated/numbers.tex"
out.write_text("% generated by make_numbers.py -- do not edit\n" + "".join(
    f"\\newcommand{{\\{k}}}{{{v.replace('-', '$-$')}}}\n" if not v.startswith("<") else f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
print(f"{len(M)} macros -> {out}")
