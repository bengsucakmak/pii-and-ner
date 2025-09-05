#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Final Anonymization (Streaming, Offline HF NER, Low RAM) — Q&A alanlarında

Özellikler
- HF NER (offline, local_files_only=True), GPU/CPU otomatik, FP16 (CUDA varsa)
- Triage: NER %60 + Titlecase %15 + ORG eki %15 + frekans norm %10
- ALWAYS_INCLUDE: "ChatDoctor", "Chat Doctor" zorunlu anonim
- Frekans ve final replace: ijson ile streaming
- Aho–Corasick + CASEFOLD index map → Türkçe 'İ/ı' güvenli, case-insensitive ama indeksler SAPASAĞLAM
- SADECE belirtilen alanları anonimleştirir (varsayılan: question + answer)
- Çıkış: NDJSON zorunlu; opsiyonel streaming JSON array

Kullanım (örnek):
HF_HUB_OFFLINE=1 python final_anonymize_stream_offline.py \
  --candidates "/home/.../candidate_list.txt" \
  --input "/home/.../all_data.json" \
  --output-ndjson "/home/.../fully_anonymized_data.ndjson" \
  --text-keys question answer \
  --device 0 \
  --hf-batch 2048 \
  --min-conf 0.50 --min-freq 1 --accept-th 0.65 --reject-th 0.20 \
  --model "savasy/bert-base-turkish-ner-cased" \
  --also-json "/home/.../fully_anonymized_data.json"
"""

import os, sys, re, json, time, csv, unicodedata, argparse
from typing import Iterable, Dict, List, Tuple, Generator
from tqdm.auto import tqdm

# ---------------- Optional orjson (hızlı yazım) ----------------
try:
    import orjson as _orjson
    def dumps_bytes(obj): return _orjson.dumps(obj)
    def dumps_line(obj):   return _orjson.dumps(obj) + b"\n"
    HAS_ORJSON = True
except Exception:
    HAS_ORJSON = False
    def dumps_bytes(obj): return json.dumps(obj, ensure_ascii=False).encode("utf-8")
    def dumps_line(obj):   return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

# ---------------- Aho–Corasick ----------------
import ahocorasick

PLACEHOLDER = "[ANONIM_OZEL_AD]"
DEFAULT_TEXT_KEYS = ["question", "answer"]  # ← İSTEDİĞİN GİBİ: sadece Q&A
ORG_SUFFIXES = [
    "a.ş.", "aş", "a.s.", "anonim", "holding", "grup", "şirketi", "ltd", "ltd.", "limited",
    "üniversitesi", "belediyesi", "bakanlığı", "hastanesi", "kliniği", "derneği", "vakfı",
    "enstitüsü", "fakültesi", "okulları", "kurumu"
]
ALWAYS_INCLUDE = {"ChatDoctor", "Chat Doctor"}  # zorunlu anonim

TR_WORD = r"A-Za-zÇĞİÖŞÜçğıöşü"
TR_SPLIT = re.compile(rf"([{TR_WORD}]+)|([^{TR_WORD}]+)", re.UNICODE)

def is_alpha(ch: str) -> bool:
    return ch.isalpha()

def is_word_boundary(s: str, start: int, end: int) -> bool:
    # start..end (dahil) için sınır: yanlar harf olmasın
    left_ok  = (start == 0) or (not is_alpha(s[start-1]))
    right_ok = (end+1 >= len(s)) or (not is_alpha(s[end+1]))
    return left_ok and right_ok

def nfc(x: str) -> str:
    return unicodedata.normalize("NFC", x)

# ---- Casefold index map (Türkçe güvenli) ----
def casefold_with_map(s: str) -> Tuple[str, List[int]]:
    """
    s (NFC) → cf (casefold edilmiş string) ve cf_index→orig_index haritası.
    'İ'→'i̇' gibi uzamaları doğru eşler.
    """
    s = nfc(s)
    cf_parts = []
    idx_map: List[int] = []
    for i, ch in enumerate(s):
        cf = nfc(ch).casefold()
        cf_parts.append(cf)
        idx_map.extend([i]*len(cf))
    return "".join(cf_parts), idx_map

def build_aho_casefold(words: Iterable[str]):
    """
    Case-insensitive eşleşme için pattern'ler casefold edilip eklenir.
    (Tek otomaton, düşük RAM; indeks dönüşümü için casefold map kullanacağız.)
    """
    A = ahocorasick.Automaton()
    seen = set()
    for w in words:
        w = w.strip()
        if not w:
            continue
        wcf = nfc(w).casefold()
        if not wcf or wcf in seen:
            continue
        seen.add(wcf)
        A.add_word(wcf, wcf)  # payload casefold pattern
    A.make_automaton()
    return A

def aho_replace_one(s: str, automaton) -> str:
    """
    Orijinal s üzerinde case-insensitive eşleşme:
      - cf_str ve cf_index_map ile otomatonu cf_str üzerinde koştur
      - eşleşme aralıklarını orijinal indekse çevir
      - kelime sınırı kontrolü
      - aralıkları birleştir, [ANONIM_OZEL_AD] ile değiştir
    """
    if not s:
        return s or ""
    s = nfc(s)
    cf_str, idx_map = casefold_with_map(s)

    matches = []
    for end_cf, pat in automaton.iter(cf_str):
        start_cf = end_cf - len(pat) + 1
        if start_cf < 0 or start_cf >= len(idx_map) or end_cf >= len(idx_map):
            continue
        start_i = idx_map[start_cf]
        end_i   = idx_map[end_cf]
        if is_word_boundary(s, start_i, end_i):
            matches.append((start_i, end_i))

    if not matches:
        return s

    matches.sort(key=lambda x: (x[0], x[1]))
    merged = []
    last_end = -1
    for a, b in matches:
        if a > last_end:
            merged.append((a, b)); last_end = b
        else:
            if b > last_end:
                merged[-1] = (merged[-1][0], b); last_end = b

    res = []
    prev = 0
    for a, b in merged:
        res.append(s[prev:a])
        res.append(PLACEHOLDER)
        prev = b + 1
    res.append(s[prev:])
    return "".join(res)

# ---------------- HF NER (offline) ----------------
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

def init_hf_pipeline(model_name: str, device: int) -> "pipeline":
    """
    Offline: local_files_only=True → token/internet gerekmez (model daha önce indirilmeli).
    """
    import torch
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mdl_kwargs = {"local_files_only": True}
    if device >= 0 and torch.cuda.is_available():
        mdl_kwargs["torch_dtype"] = torch.float16
    mdl = AutoModelForTokenClassification.from_pretrained(model_name, **mdl_kwargs)
    if device >= 0 and torch.cuda.is_available():
        mdl = mdl.to(f"cuda:{device}")
    mdl.eval()
    nlp = pipeline(
        "token-classification",
        model=mdl, tokenizer=tok,
        device=device,
        aggregation_strategy="simple"
    )
    return nlp

def is_per_org(label: str) -> bool:
    u = (label or "").upper()
    return ("PER" in u) or ("PERSON" in u) or ("ORG" in u)

def wrap_ctx(w: str) -> str:
    return f"{w} bugün burada."

def ner_score_words(words: List[str], nlp, batch_size: int) -> Dict[str, float]:
    words = [w for w in words if 2 <= len(w) <= 40]
    out: Dict[str, float] = {}
    total = len(words)
    with tqdm(total=total, desc="NER scoring (offline)", unit="kelime") as pbar:
        for i in range(0, total, batch_size):
            chunk = words[i:i+batch_size]
            texts = [wrap_ctx(w) for w in chunk]
            ents_list = nlp(texts, batch_size=batch_size)  # truncation vermeyelim
            for w, ents in zip(chunk, ents_list):
                sc = 0.0
                for e in ents:
                    lbl = e.get("entity_group") or e.get("entity")
                    if is_per_org(lbl):
                        sc = max(sc, float(e.get("score", 0.0)))
                out[w] = sc
            pbar.update(len(chunk))
    return out

# ---------------- Streaming JSON okuma (ijson) ----------------
try:
    import ijson
    HAS_IJSON = True
except Exception:
    HAS_IJSON = False

def iter_json_array_objects(file_path: str) -> Generator[dict, None, None]:
    """
    JSON array dosyasını RAM'e almadan kayıt kayıt yield eder.
    ijson yoksa json.load fallback (RAM tüketir) — uyarı verir.
    """
    if HAS_IJSON:
        with open(file_path, "rb") as f:
            for obj in ijson.items(f, "item"):
                yield obj
    else:
        # Fallback: küçük dosyalar için
        print("[warn] ijson yok, json.load kullanılıyor (RAM kullanımı artar).", file=sys.stderr)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for obj in data:
                yield obj
        else:
            raise ValueError("Girdi JSON bir array olmalı.")

# ---------------- Yardımcılar ----------------
def looks_clean(w: str) -> bool:
    # harf-only; 2..40; ' ve ’ çıkarılır
    if not (2 <= len(w) <= 40): return False
    ww = w.replace("’","").replace("'","")
    return ww.isalpha()

def titlecase_tr(w: str) -> bool:
    return len(w) > 1 and w[0].isupper()

def has_org_suffix(w: str) -> bool:
    lw = w.lower()
    return any(lw.endswith(suf) for suf in ORG_SUFFIXES)

def combined_score(word: str, ner_conf: float, freq: int, max_freq_norm: int) -> float:
    """
    s = 0.6*ner + 0.15*title + 0.15*orgsuffix + 0.1*freq_norm
    """
    t = 1.0 if titlecase_tr(word) else 0.0
    o = 1.0 if has_org_suffix(word) else 0.0
    fn = min(freq, max_freq_norm) / max(1.0, float(max_freq_norm))
    return 0.6*ner_conf + 0.15*t + 0.15*o + 0.1*fn

def stream_frequency(input_json: str, text_keys: List[str], vocab_lower: set) -> Dict[str, int]:
    """
    Belirtilen text_keys alanlarında adayların (lower) frekanslarını sayar.
    """
    freq: Dict[str, int] = {w: 0 for w in vocab_lower}
    total = 0
    with tqdm(desc="Freq scan (stream)", unit="kayıt") as pbar:
        for obj in iter_json_array_objects(input_json):
            total += 1
            for key in text_keys:
                txt = obj.get(key)
                if txt is None:
                    continue  # Q&A dışındaki alanlar yoksa atla
                for w, nw in TR_SPLIT.findall(txt or ""):
                    if w:
                        lw = w.lower()
                        if lw in freq:
                            freq[lw] += 1
            if total % 5000 == 0:
                pbar.update(5000)
        if total % 5000:
            pbar.update(total % 5000)
    return freq

def stream_anonymize(input_json: str, text_keys: List[str], automaton, ndjson_out: str, json_array_out: str = ""):
    """
    Kayıtları teker teker okur, sadece text_keys alanlarını Aho ile anonimleştirir,
    NDJSON (zorunlu) ve opsiyonel streaming JSON array yazar.
    """
    write_json_array = bool(json_array_out)
    f_json = None
    if write_json_array:
        f_json = open(json_array_out, "wb")
        f_json.write(b"[\n")
        first = True

    with open(ndjson_out, "wb") as fout:
        total = 0
        with tqdm(desc="Final anonymization (stream)", unit="kayıt") as pbar:
            for obj in iter_json_array_objects(input_json):
                total += 1
                for k in text_keys:
                    if k in obj:
                        obj[k] = aho_replace_one(obj.get(k) or "", automaton)

                bline = dumps_line(obj)
                fout.write(bline)

                if write_json_array:
                    if not first:
                        f_json.write(b",\n")
                    f_json.write(dumps_bytes(obj))
                    first = False

                if total % 2000 == 0:
                    pbar.update(2000)
            if total % 2000:
                pbar.update(total % 2000)

    if write_json_array and f_json:
        f_json.write(b"\n]\n")
        f_json.close()

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser(description="Streaming offline HF NER anonymizer (low RAM, Q&A fields)")
    ap.add_argument("--candidates", required=True, help="candidate_list.txt")
    ap.add_argument("--input", required=True, help="all_data.json (JSON array)")
    ap.add_argument("--output-ndjson", required=True, help="NDJSON çıktı dosyası")
    ap.add_argument("--also-json", default="", help="(opsiyonel) streaming JSON array çıktısı")
    ap.add_argument("--text-keys", nargs="+", default=DEFAULT_TEXT_KEYS,
                    help="Anonimleştirilecek alanlar. Örn: --text-keys question answer")
    ap.add_argument("--device", type=int, default=0, help="0=cuda:0, -1=cpu")
    ap.add_argument("--hf-batch", type=int, default=2048, help="NER batch size (VRAM'e göre)")
    ap.add_argument("--model", default="savasy/bert-base-turkish-ner-cased", help="HF NER modeli (lokalde olmalı)")
    ap.add_argument("--model2", default="", help="Opsiyonel ikinci model (ensemble)")
    ap.add_argument("--ensemble", choices=["avg","max"], default="avg")
    ap.add_argument("--min-conf", type=float, default=0.50)
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--accept-th", type=float, default=0.65)
    ap.add_argument("--reject-th", type=float, default=0.20)
    ap.add_argument("--max-freq-norm", type=int, default=100)
    ap.add_argument("--dump-dir", default="", help="Triage dosyaları için klasör (varsayılan candidates dizini)")
    args = ap.parse_args()

    cand_path = os.path.abspath(args.candidates)
    inp_path  = os.path.abspath(args.input)
    out_nd    = os.path.abspath(args.output_ndjson)
    out_json  = os.path.abspath(args.also_json) if args.also_json else ""

    if not os.path.exists(cand_path):
        print(f"Error: candidate_list yok: {cand_path}", file=sys.stderr); sys.exit(1)
    if not os.path.exists(inp_path):
        print(f"Error: input JSON yok: {inp_path}", file=sys.stderr); sys.exit(1)

    dump_dir = os.path.abspath(args.dump_dir or os.path.dirname(cand_path))
    os.makedirs(dump_dir, exist_ok=True)

    # 1) Adaylar
    with open(cand_path, "r", encoding="utf-8") as f:
        candidates = [ln.strip() for ln in f if ln.strip()]
    candidates = [w for w in candidates if 2 <= len(w) <= 40]  # temel filtre
    if not candidates:
        print("Uyarı: Aday listesi boş."); sys.exit(0)

    # 2) NER (offline) + opsiyonel ensemble
    nlp1 = init_hf_pipeline(args.model, device=args.device)
    conf1 = ner_score_words(candidates, nlp1, batch_size=args.hf_batch)
    conf = conf1
    if args.model2:
        nlp2 = init_hf_pipeline(args.model2, device=args.device)
        conf2 = ner_score_words(candidates, nlp2, batch_size=args.hf_batch)
        merged = {}
        for w in candidates:
            s1 = float(conf1.get(w, 0.0)); s2 = float(conf2.get(w, 0.0))
            merged[w] = (s1 + s2)/2.0 if args.ensemble == "avg" else max(s1, s2)
        conf = merged

    # 3) Frekans (stream, sadece verilen alanlarda)
    vocab_lower = {w.lower() for w in candidates}
    freq_lower = stream_frequency(inp_path, args.text_keys, vocab_lower)
    orig2lower = {w: w.lower() for w in candidates}

    # 4) Skorla & triage
    auto_accept, auto_reject = set(), set()
    triage_rows: List[Tuple[str, float, float, int, str]] = []

    for w in candidates:
        c = float(conf.get(w, 0.0))
        f = int(freq_lower.get(orig2lower[w], 0))
        s = combined_score(w, c, f, args.max_freq_norm)

        if w in ALWAYS_INCLUDE:
            bucket = "accept"; auto_accept.add(w)
        else:
            if c < args.min_conf or f < args.min_freq:
                bucket = "reject"; auto_reject.add(w)
            elif s >= args.accept_th:
                bucket = "accept"; auto_accept.add(w)
            elif s <= args.reject_th:
                bucket = "reject"; auto_reject.add(w)
            else:
                # RAM korumak için review havuzu tutmuyoruz; arada kalanları da reddediyoruz
                bucket = "reject"; auto_reject.add(w)

        triage_rows.append((w, s, c, f, bucket))

    # Zorunlu dahil & temizleme
    auto_accept |= ALWAYS_INCLUDE
    auto_reject -= ALWAYS_INCLUDE

    # 5) Triage dökümleri
    def dump_lines(path, items: Iterable[str]):
        with open(path, "w", encoding="utf-8") as f:
            for it in sorted(set(items)):
                f.write(it + "\n")
    dump_lines(os.path.join(dump_dir, "auto_accept.txt"), auto_accept)
    dump_lines(os.path.join(dump_dir, "auto_reject.txt"), auto_reject)
    with open(os.path.join(dump_dir, "triage_dump.csv"), "w", encoding="utf-8", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["word","score","ner_conf","freq","bucket"])
        for (w,s,c,f_,b) in triage_rows:
            wcsv.writerow([w, f"{s:.4f}", f"{c:.4f}", f_, b])

    print(f"[triage] auto_accept={len(auto_accept)} | auto_reject={len(auto_reject)}")
    print(f"[paths] {dump_dir}/auto_accept.txt, auto_reject.txt, triage_dump.csv")

    if not auto_accept:
        print("Uyarı: final liste boş. Çıkılıyor."); sys.exit(0)

    # 6) Aho kur ve final anonimleştirme (yalnızca text-keys üzerinde)
    aho = build_aho_casefold(auto_accept)
    t0 = time.time()
    stream_anonymize(inp_path, args.text_keys, aho, ndjson_out=out_nd, json_array_out=out_json)
    took = (time.time()-t0)/60.0
    msg = f"[done] NDJSON: {out_nd}"
    if out_json:
        msg += f" | JSON: {out_json}"
    print(msg + f" | süre: {took:.1f} dk")

if __name__ == "__main__":
    main()
