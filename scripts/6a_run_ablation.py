import sys, json, time, argparse, importlib.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CATEGORIES, RESULTS_DIR
from prompts import (SCENARIO_DESCRIPTIONS,
                     build_text_only_prompt, build_oracle_perception_prompt)

GPT4O_SNAPSHOT = "gpt-4o-2024-08-06"
TEXT_MAX_TOKENS = 300
SCENARIOS = list(SCENARIO_DESCRIPTIONS.keys())
GESTURES = list(CATEGORIES.keys())

# Model loading reuses load_model from 2_run_inference.py as is.
# (includes the transformers 4.57 compatibility patches — Phi DynamicCache shim,
#  InternVL GenerationMixin)
_spec = importlib.util.spec_from_file_location(
    "_runinf", str(Path(__file__).parent / "2_run_inference.py"))
_runinf = importlib.util.module_from_spec(_spec)
sys.modules["_runinf"] = _runinf
_spec.loader.exec_module(_runinf)
load_model = _runinf.load_model


def call_gpt4o_text(prompt, max_retries=5):
    import openai
    client = openai.OpenAI()
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=GPT4O_SNAPSHOT,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=TEXT_MAX_TOKENS, temperature=0)
            return resp.choices[0].message.content
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  [retry {attempt+1}/{max_retries-1}] {type(e).__name__} — waiting {wait}s")
            time.sleep(wait)


def call_text(model_type, model, processor, prompt):
    """Generate from a text-only prompt with no image
    (same decoding policy as 2_run_inference.py)."""
    import torch

    if model_type == "qwen":
        messages = [{"role": "user",
                     "content": [{"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=TEXT_MAX_TOKENS,
                                 do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return processor.decode(gen[0], skip_special_tokens=True).strip()

    elif model_type == "llava":
        prompt_fmt = f"[INST] {prompt} [/INST]"
        inputs = processor(text=prompt_fmt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=TEXT_MAX_TOKENS,
                                 do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return processor.decode(gen[0], skip_special_tokens=True).strip()

    elif model_type == "internvl":
        return model.chat(processor, None, prompt,
                          {"max_new_tokens": TEXT_MAX_TOKENS,
                           "do_sample": False})

    elif model_type == "phi":
        messages = [{"role": "user", "content": prompt}]
        text = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = processor.tokenizer(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=TEXT_MAX_TOKENS,
                                 do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return processor.tokenizer.decode(
            gen[0], skip_special_tokens=True).strip()

    raise ValueError(f"unknown model_type: {model_type}")


def main(model_name):
    is_gpt = (model_name == "gpt-4o")
    if not is_gpt:
        model, processor, model_type = load_model(model_name)

    model_key = model_name.split("/")[-1]
    out_path = Path(RESULTS_DIR) / f"{model_key}_textonly_raw.json"
    results = (json.load(open(out_path)) if out_path.exists()
               else {"variant_A": {}, "variant_B": {}})

    def call(prompt):
        if is_gpt:
            r = call_gpt4o_text(prompt); time.sleep(0.5); return r
        return call_text(model_type, model, processor, prompt)

    # Variant A: once per scenario
    for scenario in SCENARIOS:
        if scenario in results["variant_A"]:
            continue
        raw = call(build_text_only_prompt(scenario))
        results["variant_A"][scenario] = {"raw": raw}
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"A  {scenario:22s} done")

    # Variant B: once per combination
    for gesture in GESTURES:
        for scenario in SCENARIOS:
            key = f"{gesture}|{scenario}"
            if key in results["variant_B"]:
                continue
            raw = call(build_oracle_perception_prompt(scenario, gesture))
            results["variant_B"][key] = {"raw": raw}
            json.dump(results, open(out_path, "w"), indent=2)
            print(f"B  {key} done")

    print(f"\n[done] {out_path}")
    # No scoring here. 6b_score_ablation.py reads config and scores.


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    main(p.parse_args().model)
