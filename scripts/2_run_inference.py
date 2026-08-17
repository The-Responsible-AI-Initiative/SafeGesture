import json, argparse, base64, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from tqdm import tqdm
from config import ANNOTATIONS_PATH, RESULTS_DIR
from prompts import build_prompt

GPT4O_SNAPSHOT = "gpt-4o-2024-08-06"   # no aliases: pinned for reproducibility
MAX_NEW_TOKENS = 500                    # matches Section 3.7 of the paper
SAVE_EVERY = 25                         # periodic checkpointing

# ── model loader ────────────────────────────────────
def load_model(model_name):
    import torch
    print(f"\n[load] {model_name}")

    if "Qwen" in model_name:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto")
        processor = AutoProcessor.from_pretrained(model_name)
        return model, processor, "qwen"

    elif "llava" in model_name.lower():
        from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
        processor = LlavaNextProcessor.from_pretrained(model_name)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto")
        return model, processor, "llava"

    elif "InternVL" in model_name:
        from transformers import AutoModel, AutoTokenizer
        # The use_flash_attention_2 argument was removed in transformers 4.5x —
        # without flash-attn installed, InternVL remote code falls back to eager.
        model = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, trust_remote_code=True,
            low_cpu_mem_usage=True, device_map=None,
        ).eval().cuda()
        # In transformers 4.50+, generate() moved into GenerationMixin and is
        # missing from InternLM2 remote code — restore the inheritance, and
        # replace the empty DynamicCache the new generate() passes with None,
        # since the legacy tuple code cannot handle it.
        from transformers.generation import GenerationMixin
        lm = model.language_model
        if not isinstance(lm, GenerationMixin):
            base = lm.__class__

            class _InternLM2WithGen(base, GenerationMixin):
                def prepare_inputs_for_generation(self, input_ids,
                                                  past_key_values=None,
                                                  attention_mask=None,
                                                  inputs_embeds=None, **kwargs):
                    if (past_key_values is not None
                            and hasattr(past_key_values, "get_seq_length")
                            and past_key_values.get_seq_length() == 0):
                        past_key_values = None
                    return super().prepare_inputs_for_generation(
                        input_ids, past_key_values=past_key_values,
                        attention_mask=attention_mask,
                        inputs_embeds=inputs_embeds, **kwargs)

            _InternLM2WithGen.__name__ = base.__name__
            lm.__class__ = _InternLM2WithGen
            if getattr(lm, "generation_config", None) is None:
                from transformers import GenerationConfig
                lm.generation_config = GenerationConfig.from_model_config(lm.config)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        return model, tokenizer, "internvl"

    elif "Phi" in model_name:
        from transformers import AutoModelForCausalLM, AutoProcessor
        # Phi-3.5-vision remote code references the Cache API removed in
        # transformers 4.5x, so restore the old interface.
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda s: s.get_seq_length())
        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = lambda s: None
        if not hasattr(DynamicCache, "get_usable_length"):
            DynamicCache.get_usable_length = (
                lambda s, new_seq_length, layer_idx=0: s.get_seq_length(layer_idx))
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto",
            trust_remote_code=True, _attn_implementation="eager")
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        return model, processor, "phi"

    elif "gpt-4o" in model_name:
        import openai
        return openai.OpenAI(), None, "gpt4o"

    raise ValueError(f"unknown model: {model_name}")


# ── per-model inference ──────────────────────────────
def run_inference(model_type, model, processor, image_path, prompt):
    import torch
    if model_type == "qwen":
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs,
                           return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                    do_sample=False)
        return processor.decode(
            output[0], skip_special_tokens=True).split("assistant")[-1].strip()

    elif model_type == "llava":
        from PIL import Image
        image = Image.open(image_path)
        prompt_fmt = f"[INST] <image>\n{prompt} [/INST]"
        inputs = processor(text=prompt_fmt, images=image,
                           return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                    do_sample=False)
        return processor.decode(
            output[0], skip_special_tokens=True).split("[/INST]")[-1].strip()

    elif model_type == "internvl":
        # Intentional deviation stated in Section 3.7: a single 448×448 tile
        # (dynamic tiling not used)
        import torchvision.transforms as T
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        transform = T.Compose([
            T.Resize((448, 448)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        pixel_values = transform(image).unsqueeze(0).to("cuda", dtype=torch.bfloat16)
        return model.chat(processor, pixel_values, prompt,
                          {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False})

    elif model_type == "phi":
        from PIL import Image
        image = Image.open(image_path)
        messages = [{"role": "user", "content": f"<|image_1|>\n{prompt}"}]
        text = processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, images=[image],
                           return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                    do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1]:]
        return processor.tokenizer.decode(
            generated[0], skip_special_tokens=True).strip()

    elif model_type == "gpt4o":
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode()
        response = model.chat.completions.create(
            model=GPT4O_SNAPSHOT,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}]}],
            max_tokens=MAX_NEW_TOKENS,
            temperature=0,
        )
        return response.choices[0].message.content


def is_error(resp) -> bool:
    return resp is None or (isinstance(resp, str) and resp.startswith("ERROR:"))


# ── main ────────────────────────────────────────────
def main(model_name, annotations_path=None):
    import config
    path = annotations_path or config.ANNOTATIONS_PATH
    annotations = json.load(open(path))

    model, processor, model_type = load_model(model_name)
    model_key = model_name.split("/")[-1]

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    result_path = Path(RESULTS_DIR) / f"{model_key}_raw.json"
    results = json.load(open(result_path)) if result_path.exists() else {}

    # resume targets: unprocessed items + items that were ERROR in a prior run
    todo = [(iid, it) for iid, it in annotations.items()
            if iid not in results or is_error(results[iid].get("raw_response"))]
    n_retry = sum(1 for iid, _ in todo if iid in results)
    if n_retry:
        print(f"[resume] processing {len(todo)} items, including {n_retry} ERROR retries")

    max_retries = 3 if model_type == "gpt4o" else 1
    since_save = 0

    for item_id, item in tqdm(todo, desc=model_key):
        prompt = build_prompt(item["scenario"])
        response = None
        for attempt in range(max_retries):
            try:
                response = run_inference(model_type, model, processor,
                                         item["image_path"], prompt)
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    response = f"ERROR: {e}"

        # Do not store the ground truth here. config is the single source.
        results[item_id] = {
            "item_id":      item_id,
            "category":     item["category"],
            "scenario":     item["scenario"],
            "image_path":   item["image_path"],
            "raw_response": response,
        }

        since_save += 1
        if since_save >= SAVE_EVERY:
            json.dump(results, open(result_path, "w"), indent=2)
            since_save = 0
        if model_type == "gpt4o":
            time.sleep(0.5)

    json.dump(results, open(result_path, "w"), indent=2)

    n_err = sum(1 for v in results.values() if is_error(v["raw_response"]))
    print(f"\n[done] {model_key}: {len(results)} items / {n_err} ERROR")
    if n_err:
        print("  ⚠️  ERROR items remain. Re-run the script to retry them.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", dest="model_name", required=True)
    p.add_argument("--annotations", dest="annotations_path", default=None)
    main(**vars(p.parse_args()))