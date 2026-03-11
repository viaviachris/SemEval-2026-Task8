import subprocess
import os
import json
import time
import re
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
import torch

# --- 清洗函数 ---
def clean_answer(text: str) -> str:
    if not text: return ""
    if "I'm sorry, but I don't have the answer" in text:
        return "I'm sorry, but I don't have the answer to your question."
    text = re.sub(r"(?:Reference|Source|Ref)\s*\[\d+\][^:\n]*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*[\(\[]\s*(?:Reference|Source|Ref)\s*\[\d+\]\s*[\)\]]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\[\d+\]\s*(?:\.|$)", ".", text)
    opening_patterns = [
        r"^Based on the provided context,?\s*",
        r"^According to the (documents?|context|reference),?\s*",
        r"^The context states that\s*",
        r"^From the provided context,?\s*",
        r"^Sure,?\s*",
        r"^Here is the answer:?\s*",
    ]
    for pattern in opening_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:^|\n)\s*-\s*", " ", text)
    text = re.sub(r"(?:^|\n)\s*\d+\.\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- AutoDL 网络配置 ---
try:
    result = subprocess.run('bash -c "source /etc/network_turbo && env | grep proxy"', shell=True, capture_output=True, text=True)
    output = result.stdout
    for line in output.splitlines():
        if '=' in line:
            var, value = line.split('=', 1)
            os.environ[var] = value
except Exception:
    pass

# ================= 配置参数 =================
DATA_ROOT = Path('/root/autodl-tmp/mt-rag-benchmark')
REFERENCE_FILE = DATA_ROOT / 'human' / 'generation_tasks' / 'reference.jsonl'
OUTPUT_FILE = DATA_ROOT / 'results' / 'competition' / 'taskB_generated_answers_v11.jsonl'

API_URL = "https://api.siliconflow.cn/v1/chat/completions"
API_KEY = "sk-txtkqgnorezrfpagylnisgiyfkoztpjdypeuzaevndztvuyk"
MODEL_NAME = "Pro/deepseek-ai/DeepSeek-V3"

MAX_CONTEXTS = 5
MAX_CONTEXT_LENGTH = 16000
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
TOP_P = 1.0

# Self-Consistency
USE_SELF_CONSISTENCY = True
SELF_CONSISTENCY_N = 3
SELF_CONSISTENCY_TEMP = 0.3


MAX_WORKERS_SAMPLES = 4      
MAX_WORKERS_API = 3           


USE_QUESTION_TYPE_RETRIEVAL = True
FEW_SHOT_K = 3

# V11: 综合选优分数 (0.35*R1 + 0.35*R2 + 0.30*RL)，更贴近评测指标
SCORE_R1_WEIGHT = 0.35
SCORE_R2_WEIGHT = 0.35
SCORE_RL_WEIGHT = 0.30

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROUGE_SCORER = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

QUESTION_TYPE_HINTS = {
    "Factoid": "**STYLE (Factoid):** Give a single short fact, number, or entity. One sentence preferred. Be very concise.",
    "Explanation": "**STYLE (Explanation):** You may use 1-3 sentences. Copy key phrases from the context. Explain clearly.",
    "Comparative": "**STYLE (Comparative):** Compare items concisely. Use 1-2 sentences with key differences from context.",
    "How-To": "**STYLE (How-To):** Give steps or a brief procedure. Copy phrasing from context. 1-3 sentences.",
    "Summarization": "**STYLE (Summarization):** Summarize in 1-2 sentences. Copy key phrases from context.",
    "Keyword": "**STYLE (Keyword):** Give a short, direct answer. One phrase or sentence.",
    "Troubleshooting": "**STYLE (Troubleshooting):** Give concise solution or steps. Copy from context.",
    "Composite": "**STYLE (Composite):** Address all parts briefly. 1-3 sentences, copy from context.",
    "Opinion": "**STYLE (Opinion):** State the view from context concisely. 1-2 sentences.",
    "Non-Question": "**STYLE:** Respond briefly based on context. 1-2 sentences.",
}

GENERAL_INSTRUCTION = """You are an extractive answer system. Your goal is to extract the answer from the context using EXACT words and phrases.

CRITICAL GUIDELINES:
1. **COPY, DON'T PARAPHRASE:** Use the exact wording from the context. Copy sentences or phrases directly when possible. Avoid rewording.
2. **YES/NO:** If asked "Is/Does...", start with "Yes," or "No,".
3. **DIRECT:** Start the answer immediately. No intro fillers like "Based on the context".
4. **NO CITATIONS:** Do NOT include "Reference [1]". Just the extracted facts.
5. **UNANSWERABLE:** If context is insufficient, output EXACTLY: "I'm sorry, but I don't have the answer to your question."
"""


# --- 核心模块: V9 Question-Type 优先 + V8 结构 ---
class DynamicFewShotSelector:
    def __init__(self, reference_file, model_name='BAAI/bge-m3'):
        print(f"🔄 Initializing Selector (V9 Question-Type) on {DEVICE}...")
        local_model = DATA_ROOT / 'models' / 'transformers' / 'models--BAAI--bge-m3' / 'snapshots' / '5617a9f61b028005a4858fdac845db406aefb181'
        if local_model.exists():
            self.model = SentenceTransformer(str(local_model), device=DEVICE)
        else:
            self.model = SentenceTransformer(model_name, device=DEVICE)
        self.tasks = []
        self.questions = []
        if not os.path.exists(reference_file):
            return
        with open(reference_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    if 'targets' in item and item['targets']:
                        raw_target = item['targets'][0]['text']
                        clean_target = clean_answer(raw_target)
                        if "I'm sorry" not in clean_target and len(clean_target) > 10:
                            user_q = ""
                            for turn in reversed(item.get('input', [])):
                                if turn.get('speaker') == 'user':
                                    user_q = turn.get('text', '')
                                    break
                            if user_q:
                                qt = ""
                                qt_list = item.get("Question Type") or item.get("question_type")
                                if qt_list and isinstance(qt_list, list) and qt_list:
                                    qt = str(qt_list[0]).strip()
                                self.tasks.append({
                                    "task_id": item['task_id'],
                                    "question": user_q,
                                    "answer": clean_target,
                                    "question_type": qt
                                })
                                self.questions.append(user_q)
                except Exception:
                    continue
        print(f"✅ Loaded {len(self.tasks)} cleaned examples.")
        if self.questions:
            batch_size = 64 if DEVICE == "cuda" else 32
            q_embeddings = self.model.encode(self.questions, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
            self.question_index = faiss.IndexFlatIP(q_embeddings.shape[1])
            self.question_index.add(q_embeddings.astype(np.float32))

    def get_examples(self, query: str, current_task_id: str, k: int = 3, question_type: Optional[str] = None) -> str:
        if not self.questions:
            return ""
        n_candidates = min(k * 8, len(self.tasks))
        q_emb = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        D, I = self.question_index.search(q_emb, n_candidates)
        indices = list(I[0])
        scores = D[0]
        # V9: 同问题类型优先
        if USE_QUESTION_TYPE_RETRIEVAL and question_type:
            idx_score = [(indices[i], float(scores[i])) for i in range(len(indices))]
            same_type = sorted([x for x in idx_score if self.tasks[x[0]].get("question_type") == question_type], key=lambda x: -x[1])
            other_type = sorted([x for x in idx_score if self.tasks[x[0]].get("question_type") != question_type], key=lambda x: -x[1])
            indices = [x[0] for x in same_type] + [x[0] for x in other_type]
        selected = []
        seen_questions = set()
        for idx in indices:
            candidate = self.tasks[idx]
            if (candidate['task_id'] == current_task_id or candidate['question'].strip() == query.strip() or candidate['question'].strip() in seen_questions):
                continue
            seen_questions.add(candidate['question'].strip())
            selected.append(f"Example:\n[User]: {candidate['question']}\n[Assistant]: {candidate['answer']}")
            if len(selected) >= k:
                break
        return "\n\n".join(selected)


def get_question_type(item: dict) -> Optional[str]:
    qt_list = item.get("Question Type") or item.get("question_type")
    if qt_list and isinstance(qt_list, list) and qt_list:
        return str(qt_list[0]).strip()
    return None


def get_question_type_hint(item: dict) -> str:
    qt = get_question_type(item)
    if qt and qt in QUESTION_TYPE_HINTS:
        return QUESTION_TYPE_HINTS[qt]
    return QUESTION_TYPE_HINTS.get("Explanation", "")


def build_rag_messages(conversation_history, contexts, few_shot_prompt, question_type_hint: str = ""):
    messages = []
    context_text = ""
    valid_contexts = [ctx for ctx in contexts[:MAX_CONTEXTS] if ctx.get('text', '').strip()]
    if valid_contexts:
        max_doc_length = MAX_CONTEXT_LENGTH // len(valid_contexts)
        for i, ctx in enumerate(valid_contexts, 1):
            doc_text = ctx.get('text', '').strip()
            context_text += f"Reference [{i}]: {doc_text[:max_doc_length]}\n\n"
    else:
        context_text = "[No relevant context provided]"
    type_line = f"\n6. {question_type_hint}\n" if question_type_hint else ""
    system_content = f"""{GENERAL_INSTRUCTION}

{few_shot_prompt}

[Retrieved Context]
{context_text}

[Instructions]
1. Answer based ONLY on the [Retrieved Context].
2. **COPY from context:** Use exact words and phrases from the context. The examples above show this extractive style.
3. **PREFER FIRST PASSAGE:** When multiple passages support the answer, prefer copying exact phrases from the first (Reference [1]) passage.
4. **LENGTH:** Keep your answer to 1-3 sentences, similar in length to the examples above.
5. If context is insufficient, output EXACTLY: "I'm sorry, but I don't have the answer to your question."{type_line}
"""
    messages.append({"role": "system", "content": system_content})
    for turn in conversation_history:
        speaker = turn.get('speaker', '')
        if speaker == 'user':
            messages.append({"role": "user", "content": turn.get('text', '')})
        elif speaker in ['agent', 'model', 'assistant']:
            messages.append({"role": "assistant", "content": turn.get('text', '')})
    return messages


def _call_api_once(messages: list, temperature: float) -> Optional[str]:
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": MODEL_NAME, "messages": messages,
        "temperature": temperature, "top_p": TOP_P,
        "max_tokens": MAX_NEW_TOKENS, "stream": False
    }
    for attempt in range(3):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=120, proxies={'http': None, 'https': None})
            if response.status_code == 429:
                time.sleep(5)
                continue
            response.raise_for_status()
            result = response.json()
            if 'choices' in result and len(result['choices']) > 0:
                raw = result['choices'][0]['message']['content'].strip()
                if not raw.startswith("Error:"):
                    return clean_answer(raw)
        except Exception as e:
            print(f"API Error: {e}")
            time.sleep(2)
    return None


def _score_answer_vs_context(answer: str, context_text: str) -> float:
    """V11: 综合 ROUGE-1/2/L 选优，更贴近评测指标"""
    if not answer or not context_text:
        return 0.0
    if "I'm sorry" in answer:
        return -1.0
    s = ROUGE_SCORER.score(context_text, answer)
    return (
        SCORE_R1_WEIGHT * s['rouge1'].fmeasure
        + SCORE_R2_WEIGHT * s['rouge2'].fmeasure
        + SCORE_RL_WEIGHT * s['rougeL'].fmeasure
    )


def _generate_one_sample(args: tuple) -> Optional[dict]:
    """处理单条样本，供线程池调用"""
    idx, line, few_shot_selector = args
    try:
        item = json.loads(line.strip())
        task_id = item.get('task_id', '')
        conversation = item.get('input', [])
        contexts = item.get('contexts', [])

        current_q = ""
        for turn in reversed(conversation):
            if turn.get('speaker') == 'user':
                current_q = turn.get('text', '')
                break

        if not current_q:
            ref_ans = ""
            if 'targets' in item and item['targets']:
                ref_ans = item['targets'][0].get('text', '')
            elif 'target' in item:
                ref_ans = item['target']
            return {"idx": idx, "task_id": task_id, "prediction": "I'm sorry, but I don't have the answer to your question.", "reference": ref_ans}

        question_type_hint = get_question_type_hint(item)
        question_type = get_question_type(item)
        dynamic_examples = few_shot_selector.get_examples(current_q, task_id, k=FEW_SHOT_K, question_type=question_type)

        full_prompt_examples = f"""Here are extractive-style examples (copy phrases from context):

{dynamic_examples}

Example (Refusal):
[User]: What is the capital of Mars?
[Assistant]: I'm sorry, but I don't have the answer to your question."""

        has_context = any(ctx.get('text', '').strip() for ctx in contexts[:MAX_CONTEXTS])
        if not has_context:
            ref_ans = ""
            if 'targets' in item and item['targets']:
                ref_ans = item['targets'][0].get('text', '')
            elif 'target' in item:
                ref_ans = item['target']
            return {"idx": idx, "task_id": task_id, "prediction": "I'm sorry, but I don't have the answer to your question.", "reference": ref_ans}

        messages = build_rag_messages(conversation, contexts, full_prompt_examples, question_type_hint)
        context_text = " ".join(
            ctx.get('text', '').strip()[:2000]
            for ctx in contexts[:MAX_CONTEXTS]
            if ctx.get('text', '').strip()
        )

        if USE_SELF_CONSISTENCY and SELF_CONSISTENCY_N >= 2:
            # 并行执行 N 次 API 调用
            candidates = []
            with ThreadPoolExecutor(max_workers=min(SELF_CONSISTENCY_N, MAX_WORKERS_API)) as pool:
                futures = [pool.submit(_call_api_once, messages, SELF_CONSISTENCY_TEMP) for _ in range(SELF_CONSISTENCY_N)]
                for fut in as_completed(futures):
                    ans = fut.result()
                    if ans is not None:
                        score = _score_answer_vs_context(ans, context_text)
                        candidates.append((score, ans))
            if not candidates:
                ans = "I'm sorry, but I don't have the answer to your question."
            else:
                best = max(candidates, key=lambda x: x[0])
                ans = best[1]
        else:
            ans = _call_api_once(messages, temperature=TEMPERATURE)
            ans = ans if ans else "I'm sorry, but I don't have the answer to your question."

        ref_ans = ""
        if 'targets' in item and item['targets']:
            ref_ans = item['targets'][0].get('text', '')
        elif 'target' in item:
            ref_ans = item['target']

        return {"idx": idx, "task_id": task_id, "prediction": ans, "reference": ref_ans}
    except Exception as e:
        print(f"Error sample {idx}: {e}")
        return None


def main():
    print("=" * 60 + "\nTask B Generator (V11 - 综合选优分数)\n" + "=" * 60)
    print(f"选优: {SCORE_R1_WEIGHT}*R1+{SCORE_R2_WEIGHT}*R2+{SCORE_RL_WEIGHT}*RL | Self-consistency N={SELF_CONSISTENCY_N}")
    print(f"Device: {DEVICE}\n" + "=" * 60)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    few_shot_selector = DynamicFewShotSelector(REFERENCE_FILE)

    with open(REFERENCE_FILE, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    results = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_SAMPLES) as pool:
        tasks = [(i, line, few_shot_selector) for i, line in enumerate(lines) if line.strip()]
        futures = {pool.submit(_generate_one_sample, t): t[0] for t in tasks}

        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            r = fut.result()
            if r is not None:
                results[r["idx"]] = r

    # 按原始顺序写入
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for i in range(len(lines)):
            if i in results:
                r = results[i]
                f.write(json.dumps({"task_id": r["task_id"], "prediction": r["prediction"], "reference": r["reference"]}, ensure_ascii=False) + '\n')

    print(f"\n✅ 完成! 输出: {OUTPUT_FILE}")


if __name__ == '__main__':
    main()
