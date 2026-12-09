"""Usage: python score_llm.py MODEL OUT.csv [none|4bit]

Score open-weight LLMs on knowledge-work MMLU subjects.

For each question the model's next-token distribution over the answer
letters A-D is recorded, giving a prediction, its correctness and
uncertainty signals (max probability, margin, entropy).
"""
import sys, json, math, time
import numpy as np, pandas as pd, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

SUBJECTS = ["management", "marketing", "business_ethics", "public_relations",
            "high_school_microeconomics", "high_school_macroeconomics",
            "econometrics", "professional_accounting", "professional_law"]
LAW_SAMPLE = 400
model_name = sys.argv[1]
out = sys.argv[2]
quant = sys.argv[3] if len(sys.argv) > 3 else "none"
torch.set_num_threads(4)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_name)
if quant == "4bit":
    from transformers import BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
elif dev == "cuda":
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(dev)
else:
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
model.eval()
letters = ["A", "B", "C", "D"]
letter_ids = [tok.encode(" " + l, add_special_tokens=False)[-1] for l in letters]
letter_ids2 = [tok.encode(l, add_special_tokens=False)[-1] for l in letters]

rows = []
t0 = time.time()
for subj in SUBJECTS:
    ds = load_dataset("cais/mmlu", subj, split="test")
    idx = list(range(len(ds)))
    if subj == "professional_law":
        rng = np.random.default_rng(0)
        idx = sorted(rng.choice(len(ds), LAW_SAMPLE, replace=False).tolist())
    for i in idx:
        ex = ds[i]
        q = ex["question"].strip()
        opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, ex["choices"]))
        user = (f"The following is a multiple choice question about "
                f"{subj.replace('_', ' ')}.\n\n{q}\n{opts}\n\n"
                "Answer with the letter of the correct option only.")
        msgs = [{"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt += "Answer:"
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float().cpu()
        lp = torch.log_softmax(logits, -1)
        s = torch.stack([torch.logsumexp(torch.stack([lp[a], lp[b]]), 0)
                         for a, b in zip(letter_ids, letter_ids2)])
        p = torch.softmax(s, -1).numpy()
        pred = int(p.argmax())
        ps = np.sort(p)[::-1]
        rows.append(dict(subject=subj, qid=i, pred=pred, answer=int(ex["answer"]),
                         correct=int(pred == ex["answer"]), pmax=float(ps[0]),
                         margin=float(ps[0] - ps[1]),
                         entropy=float(-(p * np.log(p + 1e-12)).sum()),
                         ntok=int(enc["input_ids"].shape[1])))
    df = pd.DataFrame(rows)
    print(subj, len(df), round(df[df.subject == subj].correct.mean(), 3),
          f"{time.time()-t0:.0f}s", flush=True)
    df.to_csv(out, index=False)
print("done", df.correct.mean())
