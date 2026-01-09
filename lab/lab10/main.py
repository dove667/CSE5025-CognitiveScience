import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

file_name = "paragraph_word_fixation_times.json"

try:
    with open(file_name, "r", encoding="utf-8") as f:
        file = json.load(f)
except FileNotFoundError:
    print(f"错误: 文件 '{file_name}' 未找到。请确保它已存在。")

datas = []
for paragraph in file:
    processed_paragraph = {
        "paragraph": paragraph["paragraph"],
        "word_count": paragraph["word_count"],
        "words_with_fixations": paragraph["words_with_fixations"],
        "reading_times": [item for item in paragraph["reading_times"] if item[1] > 0]  # 过滤时间为 0 的元素
    }
    datas.append(processed_paragraph)

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base").to(device)
model.eval()

@torch.no_grad()
def compute_token_logprobs(text: str):
    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False, 
    )
    orig_input_ids = enc["input_ids"]          
    offsets = enc["offset_mapping"][0].tolist()

    # 准备 BOS id
    if tokenizer.bos_token_id is not None:
        bos_id = tokenizer.bos_token_id
    elif tokenizer.cls_token_id is not None:
        bos_id = tokenizer.cls_token_id
    else:
        bos_id = 151643

    bos = torch.tensor([[bos_id]], dtype=orig_input_ids.dtype)
    input_ids = torch.cat([bos, orig_input_ids], dim=1).to(device)  # [1, 1+L]

    outputs = model(input_ids=input_ids)
    logits = outputs.logits  # [1, 1+L, vocab_size]
    log_probs = torch.log_softmax(logits, dim=-1)

    # target_ids = input_ids[:, 1:]
    # log_probs_shifted = log_probs[:, :-1, :]

    token_log_probs = torch.gather(
        log_probs,
        dim=-1,
        index=input_ids.unsqueeze(-1)
    ).squeeze(-1)[0].cpu().tolist()  # 长度 1+L

    token_log_probs_no_bos = token_log_probs[1:]  # 长度 L

    raw_tokens = tokenizer.convert_ids_to_tokens(orig_input_ids[0].cpu().tolist())
    token_offsets = offsets

    filtered = [
        (tok, lp, off)
        for tok, lp, off in zip(raw_tokens, token_log_probs_no_bos, token_offsets)
        if off[0] != off[1]
    ]

    tokens = [t for t, _, _ in filtered]
    log_probs_tokens = [lp for _, lp, _ in filtered]
    surprisals = [-lp for lp in log_probs_tokens]
    offsets = [off for _, _, off in filtered]

    result = {
        "bos_token_id": bos_id,
        "tokens": tokens,
        "log_probs": log_probs_tokens,
        "surprisals": surprisals,
        "offsets": offsets,
    }
    return result

def align_word_surprisal(paragraph: str, token_level_result: dict):
    tokens = token_level_result["tokens"]
    surprisals = token_level_result["surprisals"]
    offsets = token_level_result["offsets"]

    word_surprisals = []
    token_idx = 0

    for m in re.finditer(r"\S+", paragraph):
        word = m.group()
        w_start, w_end = m.span()
        total = 0.0
        has_token = False

        while token_idx < len(tokens):
            t_start, t_end = offsets[token_idx]
            if t_end <= w_start:
                token_idx += 1
                continue
            if t_start >= w_end:
                break

            total += surprisals[token_idx]
            has_token = True
            token_idx += 1

        word_surprisals.append({
            "word": word,
            "surprisal": total if has_token else None,
        })

    return word_surprisals

results = []

for i, data in enumerate(datas):
    text = data["paragraph"]

    token_res = compute_token_logprobs(text)
    json.dump(token_res, open(f"token_logprobs{i}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    word_res = align_word_surprisal(text, token_res)
    json.dump(word_res, open(f"word_surprisals{i}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    results.append({
        "passage_index": i,
        "text": text,
        "surprisals": word_res,
    })

for w in results[0]["surprisals"][:10]:
    print(w["word"], "\t", w["surprisal"])

