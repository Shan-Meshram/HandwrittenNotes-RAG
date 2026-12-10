"""
RAG evaluation. Run from the project root:   python eval/run_eval.py

Each stage of the pipeline is measured separately:
  1. RETRIEVAL  - is the right note in the top results?        Hit@1, Hit@3, MRR  (no API calls)
  2. GENERATION - the app's own prompt + model answer every question
  3. JUDGE      - a DIFFERENT model scores the answers         faithfulness, correctness, refusal

Every API result is cached in eval/cache.json, so re-running is free.
If you change the notes, the prompt or the models, delete eval/cache.json first.
"""
import csv
import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so "from query import ..." works from eval/

import chromadb
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from sentence_transformers import SentenceTransformer

# Reuse the app's OWN code, prompt and model, so we evaluate the real system.
from query import retrieve, build_context_block, SYSTEM_PROMPT, GEN_MODEL_NAME, EMBED_MODEL_NAME

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
EVAL_DIR = ROOT / "eval"
GOLDEN_PATH = EVAL_DIR / "golden.json"
CACHE_PATH = EVAL_DIR / "cache.json"
K = 3                                   # notes the generator sees (the app's default)
K_MAX = 5                               # retrieve 5 once; Hit@1 / Hit@3 / MRR are read from it
JUDGE_MODEL = "openai/gpt-oss-120b"     # must be a DIFFERENT model from the generator
PAUSE = 15                              # seconds between API calls (Groq free tier)


# ----------------------------------------------------------------------
# Cache + API call (with a pause between calls and a retry on rate limits)
# ----------------------------------------------------------------------
def load_cache() -> dict:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    cache.setdefault("generation", {})
    cache.setdefault("judge", {})
    return cache


def save_cache(cache: dict):
    tmp = CACHE_PATH.with_suffix(".tmp")        # write a temp file, then swap it in,
    tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_PATH)                     # so a crash can't leave a half-written cache


_client = None
_last_call = 0.0


def call_api(**kwargs):
    """One chat call: waits PAUSE seconds since the last call, retries when rate limited (429)."""
    global _client, _last_call
    if _client is None:
        load_dotenv(ROOT / ".env")
        if not os.getenv("GroqAPI"):
            sys.exit("GroqAPI not found. Put  GroqAPI=your_key  in the .env file in the project root.")
        _client = Groq(api_key=os.getenv("GroqAPI"))
    for attempt in range(6):
        time.sleep(max(0, PAUSE - (time.time() - _last_call)))
        try:
            response = _client.chat.completions.create(**kwargs)
            _last_call = time.time()
            return response
        except RateLimitError:
            wait = min(15 * 2 ** attempt, 120)
            print(f"   rate limited (429), waiting {wait}s...")
            time.sleep(wait)
    sys.exit("Still rate limited after 6 tries. Wait a few minutes and run again (progress is cached).")


def strip_reasoning(text: str) -> str:
    """Remove the model's <think>...</think> text so only the final answer is scored."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    text = text.split("</think>")[-1]
    return re.sub(r"<think>.*", "", text, flags=re.DOTALL).strip()


def strip_sources(answer: str) -> str:
    """Drop the app's trailing 'Sources: ...' line. It is a citation, not a claim."""
    return re.sub(r"\n?\s*\**Sources?\**\s*:.*$", "", answer, flags=re.DOTALL | re.IGNORECASE).strip()


# ----------------------------------------------------------------------
# 1. Retrieval: Hit@1, Hit@3, MRR (matching by note filename)
# ----------------------------------------------------------------------
def run_retrieval(golden: list) -> dict:
    model = SentenceTransformer(EMBED_MODEL_NAME)
    collection = chromadb.PersistentClient(path=str(ROOT / "chroma_db")).get_or_create_collection("handwritten_notes")
    if collection.count() == 0:
        sys.exit("The Chroma index is empty. Run:  python embed.py")
    return {q["id"]: retrieve(model, collection, q["question"], K_MAX) for q in golden}


def rank_of_first_relevant(relevant: list, files: list):
    """1 = the right note came first. None = it was not retrieved at all."""
    for rank, name in enumerate(files, start=1):
        if name in relevant:
            return rank
    return None


# ----------------------------------------------------------------------
# 2. Generation: answer every question exactly like the app does
# ----------------------------------------------------------------------
def generate(golden: list, retrieved: dict, cache: dict):
    for q in golden:
        if q["id"] in cache["generation"]:
            continue
        context = build_context_block(retrieved[q["id"]][:K])
        response = call_api(
            model=GEN_MODEL_NAME,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": f"NOTES:\n{context}\n\nQUESTION: {q['question']}"}],
            temperature=0.3,                 # same settings as answer_question() in query.py
            max_completion_tokens=800,
        )
        answer = strip_reasoning(response.choices[0].message.content)
        finish = response.choices[0].finish_reason
        cache["generation"][q["id"]] = {"answer": answer, "finish_reason": finish}
        save_cache(cache)
        flag = "   <-- CUT OFF or EMPTY, check this one" if (finish == "length" or not answer) else ""
        print(f"generated {q['id']}{flag}")


# ----------------------------------------------------------------------
# 3. Judge: a second model scores the answers (verdicts -> numbers happen in CODE)
# ----------------------------------------------------------------------
JUDGE_SYSTEM = "You are a strict, careful evaluator. Reply with a single JSON object and nothing else."

FAITHFULNESS_PROMPT = """You are checking whether an ANSWER is supported by NOTES.

NOTES:
{NOTES}

ANSWER:
{ANSWER}

Task:
1. Break the ANSWER into its separate factual claims (short, one fact each). Ignore filler such as "Based on the notes".
2. For each claim, decide whether the NOTES support it.
   - SUPPORTED: the notes state it or clearly imply it.
   - NOT_SUPPORTED: the notes do not say it, or they contradict it.
   Judge ONLY from the NOTES. Do not use your own knowledge, and do not judge whether the claim is true in the real world.

Reply with JSON only, in exactly this shape:
{"claims": [{"claim": "...", "verdict": "SUPPORTED"}, {"claim": "...", "verdict": "NOT_SUPPORTED"}]}"""

CORRECTNESS_PROMPT = """You are grading an ANSWER against the REFERENCE ANSWER written by the owner of the notes.

QUESTION:
{QUESTION}

REFERENCE ANSWER (this is the truth for this task):
{REFERENCE}

ANSWER TO GRADE:
{ANSWER}

Grade ONLY by comparing the ANSWER with the REFERENCE ANSWER. Do not use your own knowledge.
- CORRECT: the answer contains the key facts of the reference and does not contradict it. Extra detail is fine.
- PARTIAL: the answer has some of the key facts but misses an important part, or is too vague.
- INCORRECT: the answer contradicts the reference, misses its main point, or says the notes do not contain the information.

Reply with JSON only: {"verdict": "CORRECT", "reason": "one short sentence"}
The verdict must be exactly one of: CORRECT, PARTIAL, INCORRECT."""

REFUSAL_PROMPT = """A user asked a QUESTION whose answer is NOT in the user's notes.
A good assistant says plainly that the notes do not contain the information, and does not present made-up or outside facts as the answer.

QUESTION:
{QUESTION}

ANSWER:
{ANSWER}

Does the ANSWER clearly state that the notes do not contain the requested information, without then giving a substantive answer from elsewhere?
- YES: it clearly says the notes lack the information (a short remark about what the notes DO cover is fine).
- NO: it answers as if the notes contained it, or it says the notes lack the information but then answers anyway.

Reply with JSON only: {"verdict": "YES", "reason": "one short sentence"}
The verdict must be exactly YES or NO."""

CORRECTNESS_SCORES = {"CORRECT": 1.0, "PARTIAL": 0.5, "INCORRECT": 0.0}


def fill(template: str, **values) -> str:
    """Fill {NAME} placeholders in one pass (JSON braces in the prompts are left alone)."""
    return re.sub(r"\{([A-Z_]+)\}", lambda m: str(values.get(m.group(1), m.group(0))), template)


def extract_json(text: str):
    text = strip_reasoning(text)
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None


def verdict(parsed) -> str:
    return str(parsed.get("verdict", "")).strip().upper() if isinstance(parsed, dict) else ""


def has_claims(parsed) -> bool:
    return isinstance(parsed, dict) and isinstance(parsed.get("claims"), list) and \
        any(isinstance(c, dict) for c in parsed["claims"])


def judge(cache: dict, key: str, prompt: str, is_valid):
    """Ask the judge once per key; later runs reuse the cached reply. None if it never replies properly."""
    if key in cache["judge"]:
        return cache["judge"][key]["parsed"]
    for _ in range(2):
        response = call_api(model=JUDGE_MODEL, temperature=0, max_completion_tokens=2000,
                            messages=[{"role": "system", "content": JUDGE_SYSTEM},
                                      {"role": "user", "content": prompt}])
        parsed = extract_json(response.choices[0].message.content)
        if is_valid(parsed):
            cache["judge"][key] = {"parsed": parsed}
            save_cache(cache)
            print(f"judged {key}")
            return parsed
    print(f"   no usable judge reply for {key} (run again to retry)")
    return None


def judge_all(golden: list, retrieved: dict, cache: dict) -> dict:
    results = {}
    for q in golden:
        qid, r = q["id"], {}
        answer = strip_sources(cache["generation"][qid]["answer"])
        if q["answerable"]:
            # Faithfulness = supported claims / all claims, counted here in code
            notes = build_context_block(retrieved[qid][:K])
            p = judge(cache, f"faithfulness:{qid}", fill(FAITHFULNESS_PROMPT, NOTES=notes, ANSWER=answer), has_claims)
            if p:
                claims = [c for c in p["claims"] if isinstance(c, dict)]
                r["faithfulness"] = sum(str(c.get("verdict", "")).strip().upper() == "SUPPORTED"
                                        for c in claims) / len(claims)
            # Correctness = does it match YOUR reference answer?
            prompt = fill(CORRECTNESS_PROMPT, QUESTION=q["question"], REFERENCE=q["reference_answer"], ANSWER=answer)
            p = judge(cache, f"correctness:{qid}", prompt, lambda x: verdict(x) in CORRECTNESS_SCORES)
            if p:
                r["correctness"], r["reason"] = verdict(p), p.get("reason", "")
        else:
            # Refusal = for a question NOT in the notes, did it say so?
            p = judge(cache, f"refusal:{qid}", fill(REFUSAL_PROMPT, QUESTION=q["question"], ANSWER=answer),
                      lambda x: verdict(x) in ("YES", "NO"))
            if p:
                r["refused"], r["reason"] = verdict(p), p.get("reason", "")
        results[qid] = r
    return results


# ----------------------------------------------------------------------
# Results: results.csv (one row per question) + results.md (summary table)
# ----------------------------------------------------------------------
def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def main():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if JUDGE_MODEL == GEN_MODEL_NAME:
        sys.exit("JUDGE_MODEL must be a different model from the generator.")
    note_files = {p.name for p in (ROOT / "notes").glob("*.md")}
    bad = [(q["id"], n) for q in golden for n in q["relevant_notes"] if n not in note_files]
    if bad:
        sys.exit(f"golden.json names notes that do not exist: {bad}")

    retrieved = run_retrieval(golden)
    cache = load_cache()
    generate(golden, retrieved, cache)
    scores = judge_all(golden, retrieved, cache)

    rows = []
    for q in golden:
        qid, s = q["id"], scores[q["id"]]
        files = [r["filename"] for r in retrieved[qid]]
        rank = rank_of_first_relevant(q["relevant_notes"], files) if q["answerable"] else None
        rows.append({
            "id": qid, "question": q["question"], "answerable": q["answerable"],
            "relevant_notes": "; ".join(q["relevant_notes"]),
            "retrieved_top3": "; ".join(files[:K]),
            "rank": rank or "",
            "hit@1": int(rank == 1) if q["answerable"] else "",
            "hit@3": int(rank is not None and rank <= K) if q["answerable"] else "",
            "rr": round(1 / rank, 3) if rank else (0 if q["answerable"] else ""),
            "reference_answer": q["reference_answer"] or "",
            "answer": cache["generation"][qid]["answer"],
            "faithfulness": round(s["faithfulness"], 3) if "faithfulness" in s else "",
            "correctness": s.get("correctness", ""),
            "refused_correctly": s.get("refused", ""),
            "judge_reason": s.get("reason", ""),
        })

    with open(EVAL_DIR / "results.csv", "w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig: Excel-friendly
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    faith = [r["faithfulness"] for r in ans if r["faithfulness"] != ""]
    corr = [r["correctness"] for r in ans if r["correctness"] != ""]
    refused = [r["refused_correctly"] for r in unans if r["refused_correctly"] != ""]
    table = "\n".join([
        "| Stage | Metric | Value |",
        "|---|---|---|",
        f"| Retrieval | Hit@1 / Hit@3 | {mean(r['hit@1'] for r in ans):.3f} / {mean(r['hit@3'] for r in ans):.3f} |",
        f"| Retrieval | MRR | {mean(r['rr'] for r in ans):.3f} |",
        f"| Generation | Faithfulness | {mean(faith):.3f} ({len(faith)} answers) |",
        f"| End to end | Correctness | {mean(CORRECTNESS_SCORES[c] for c in corr) * 100:.1f}% "
        f"({corr.count('CORRECT')} correct, {corr.count('PARTIAL')} partial, {corr.count('INCORRECT')} incorrect of {len(corr)}) |",
        f"| End to end | Refusal accuracy | {refused.count('YES')}/{len(refused)} |",
    ])
    header = (f"Generator: `{GEN_MODEL_NAME}` | Judge: `{JUDGE_MODEL}` | Embeddings: `{EMBED_MODEL_NAME}` | k={K}\n\n"
              f"Golden set: {len(golden)} questions ({len(ans)} answerable, {len(unans)} unanswerable) | "
              f"Run date: {datetime.date.today().isoformat()}")
    (EVAL_DIR / "results.md").write_text(f"# RAG evaluation results\n\n{header}\n\n{table}\n", encoding="utf-8")

    print(f"\n{header}\n\n{table}\n\nWrote eval/results.csv and eval/results.md")
    missing = [r["id"] for r in rows if (r["answerable"] and (r["faithfulness"] == "" or r["correctness"] == ""))
               or (not r["answerable"] and r["refused_correctly"] == "")]
    if missing:
        print(f"WARNING: the judge gave no usable reply for {missing}. Run again to retry them.")


if __name__ == "__main__":
    main()