import json, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "baseline")
from baseline import calculate_metrics, sari_score

SMALL = dict(zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, thirteen=13,
             fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20, thirty=30, forty=40, fifty=50,
             sixty=60, seventy=70, eighty=80, ninety=90)
SCALES = dict(hundred=100, thousand=1000, million=1000000)
WORD = "(?:" + "|".join(list(SMALL) + list(SCALES)) + ")"
SEQ = re.compile(rf"\b{WORD}(?:(?:\s+and\s+|[\s-]+){WORD})*\b", re.I)
NUM = re.compile(r"\d+(?:[.,]\d+)*%?")

def to_digits(text):
    def repl(m):
        words = [w for w in re.split(r"[\s-]+", m.group(0).lower()) if w != "and"]
        if words == ["one"]:
            return m.group(0)
        total = cur = 0
        for w in words:
            if w in SMALL: cur += SMALL[w]
            elif w == "hundred": cur = (cur or 1) * 100
            else: total += (cur or 1) * SCALES[w]; cur = 0
        return str(total + cur)
    return SEQ.sub(repl, text)

def numbers(text):
    return {n.rstrip("%").replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+%?", n) else n.rstrip("%") for n in NUM.findall(to_digits(text))}

def added(source, output):
    return bool(numbers(output) - numbers(source))

def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w: return 0
    if len(w) <= 3: return 1
    w = re.sub(r"(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    return max(1, len(re.findall(r"[aeiouy]+", w)) or 1)

def flesch(text):
    sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.strip()) if s.strip()]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not sents or not words: return None
    syl = sum(syllables(w) for w in words)
    return max(0.0, min(100.0, 206.835 - 1.015 * len(words) / len(sents) - 84.6 * syl / len(words)))

def mean_flesch(texts):
    vals = [v for v in (flesch(t) for t in texts if t.strip()) if v is not None]
    return float(np.mean(vals))

def boot(values, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

read = lambda p: pd.read_csv(p, keep_default_na=False)
out = {}

sent = {
    "BART-base beh 1": "baseline/bart_sentence_results_1/sentence_test_predictions.csv",
    "BART-base beh 2": "baseline/bart_sentence_results_2/sentence_test_predictions.csv",
    "BART-large": "baseline/bart_large_sentence_results/sentence_test_predictions.csv",
    "GPT-2 medium": "baseline/gpt2_sentence_results/sentence_test_predictions.csv",
    "Llama-3.2-3B": "llama/results/sent3b_test_preds.csv",
    "Qwen3-4B": "qwen-baseline/results/sentence_test_predictions.csv",
}
base = read(sent["BART-base beh 2"])
frames = {"Kópia vstupu": base.assign(prediction=base.source)}
for name, path in sent.items():
    frames[name] = read(path)
for name, df in frames.items():
    assert (df.source.str.replace(chr(13), "").values == base.source.str.replace(chr(13), "").values).all(), name

q = frames["Qwen3-4B"]
ne = q.reference.str.strip() != ""
out["qwen_all"] = calculate_metrics(q.source.tolist(), q.prediction.tolist(), q.reference.tolist(), ["sari", "bleu", "bertscore"], "cuda")
out["qwen_nonempty"] = calculate_metrics(q[ne].source.tolist(), q[ne].prediction.tolist(), q[ne].reference.tolist(), ["sari", "bleu", "bertscore"], "cuda")
out["qwen_stats"] = {"copied": int((q.prediction.str.strip() == q.source.str.strip()).sum()), "empty_pred": int((q.prediction.str.strip() == "").sum()),
                     "correct_del": int(((q.prediction.str.strip() == "") & ~ne).sum())}

rows = []
sari = {}
for name, df in frames.items():
    s = np.array([sari_score(a, b, c) for a, b, c in zip(df.source, df.prediction, df.reference)])
    sari[name] = s
    nonempty_out = df[df.prediction.str.strip() != ""]
    rows.append({"system": name, "sari": s.mean(), "ci": boot(s),
                 "added_numbers": float(np.mean([added(a, b) for a, b in zip(nonempty_out.source, nonempty_out.prediction)])),
                 "flesch": mean_flesch(df.prediction)})
ref = base[base.reference.str.strip() != ""]
rows.append({"system": "Referencia", "added_numbers": float(np.mean([added(a, b) for a, b in zip(ref.source, ref.reference)])), "flesch": mean_flesch(ref.reference)})
rows.append({"system": "Vstup (zdroj)", "flesch": mean_flesch(base.source)})
out["sentences"] = rows
out["sent_paired"] = {name: boot(sari["BART-base beh 2"] - sari[name]) for name in sari if name != "BART-base beh 2"}

docs = {
    "BART-base (val)": "baseline/bart_document_results/document_val_predictions.csv",
    "Qwen3-4B zero-shot (val)": "qwen/results/document/zeroshot_v2_val/predictions.csv",
    "Qwen3-4B QLoRA (val)": "qwen/results/document/finetuned_v2_val/predictions.csv",
    "BART-base (test)": "baseline/bart_document_results/document_test_predictions.csv",
    "GPT-2 medium (test)": "baseline/gpt2_document_results/document_test_predictions.csv",
    "Llama-3.2-3B (test)": "llama/results/doc3b_test_preds.csv",
    "Qwen3-4B QLoRA (test)": "qwen/results/document/finetuned_v2_test/predictions.csv",
}
drows = []
dsari = {}
for name, path in docs.items():
    df = read(path)
    s = np.array([sari_score(a, b, c) for a, b, c in zip(df.source, df.prediction, df.reference)])
    dsari[name] = (df.pair_id.tolist(), s)
    drows.append({"system": name, "n": len(df), "sari": s.mean(), "ci": boot(s),
                  "added_numbers": float(np.mean([added(a, b) for a, b in zip(df.source, df.prediction)])),
                  "flesch": mean_flesch(df.prediction), "flesch_src": mean_flesch(df.source), "flesch_ref": mean_flesch(df.reference),
                  "ref_added_numbers": float(np.mean([added(a, b) for a, b in zip(df.source, df.reference)])),
                  "words": float(df.prediction.str.split().str.len().mean())})
out["documents"] = drows
ids_l, s_l = dsari["Llama-3.2-3B (test)"]
ids_q, s_q = dsari["Qwen3-4B QLoRA (test)"]
order = {pid: i for i, pid in enumerate(ids_l)}
paired = [s_q[i] - s_l[order[pid]] for i, pid in enumerate(ids_q) if pid in order]
out["doc_paired_qwen_minus_llama"] = {"n": len(paired), "ci": boot(paired)}
out["doc_paired_qwen_minus"] = {}
for name in ("BART-base (test)", "GPT-2 medium (test)"):
    ids, scores = dsari[name]
    order = {pid: i for i, pid in enumerate(ids)}
    diff = [s_q[i] - scores[order[pid]] for i, pid in enumerate(ids_q) if pid in order]
    out["doc_paired_qwen_minus"][name] = {"n": len(diff), "ci": boot(diff)}
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
