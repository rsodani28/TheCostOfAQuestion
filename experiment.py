"""
experiment.py
Run all questions on all LLMs and log energy/emissions per inference.

Requirements (install first):
    pip install codecarbon pandas python-dotenv requests

You ALSO need the client lib(s) for whatever LLM provider(s) you use
(e.g. `pip install openai groq` etc.).
"""

import os
import json
from pathlib import Path
from functools import lru_cache
from typing import List

import pandas as pd
import torch
from codecarbon import EmissionsTracker
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

# Where your questions live.
# Accepts either a flat list of {"id": "...", "category": "...", "text": "..."}
# or the provided dataset.json structure with sections/categories/questions.
QUESTIONS_PATH = "dataset.json"

# Where to write results
RESULTS_CSV = os.getenv("RESULTS_CSV", "llm_inference_results.csv")

# Country code for CodeCarbon (3-letter ISO, e.g. "USA")
COUNTRY_ISO = "USA"

# Default HF token placeholder; set HUGGINGFACE_TOKEN in your env or .env file.
DEFAULT_HF_TOKEN = ""

# Overrideable power assumptions (W) and PUE for CodeCarbon when hardware
# introspection is limited on Windows.
CPU_POWER_W = float(os.getenv("CPU_POWER_W", "90"))
RAM_POWER_W = float(os.getenv("RAM_POWER_W", "10"))
PUE = float(os.getenv("PUE", "1.1"))

# List of models you want to test.
# You can change "provider" and "model_id" to match your actual setup.
MODELS = [
    {
        "name": "phi-3.5-mini-instruct",
        "provider": "local-hf",
        "model_id": "microsoft/Phi-3.5-mini-instruct",
    },
    {
        "name": "deepseek-r1-distill-1.5b",
        "provider": "local-hf",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    },
    {
        "name": "qwen2.5-3b",
        "provider": "local-hf",
        "model_id": "Qwen/Qwen2.5-3B",
    },
    {
        "name": "gemma-2-2b",
        "provider": "local-hf",
        "model_id": "google/gemma-2-2b",
    },
    {
        "name": "llama-3.2-3b",
        "provider": "local-hf",
        "model_id": "meta-llama/Llama-3.2-3B",
    },
]

# ----------------------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------------------

load_dotenv()
if DEFAULT_HF_TOKEN and not os.getenv("HUGGINGFACE_TOKEN"):
    os.environ["HUGGINGFACE_TOKEN"] = DEFAULT_HF_TOKEN


def flatten_dataset(dataset: dict) -> List[dict]:
    """Convert the provided dataset.json structure into a flat question list."""
    questions = []
    qid = 1

    for section in dataset.get("sections", []):
        section_name = section.get("name", "Unlabeled Section")
        for category in section.get("categories", []):
            cat_name = category.get("name", "Unlabeled Category")
            cat_idx = 1

            # Some categories include shared context (passage/prompt/sample response)
            context_parts = []
            if "passage" in category:
                context_parts.append(f"Passage:\n{category['passage']}")
            if "prompt" in category:
                context_parts.append(f"Prompt:\n{category['prompt']}")
            if "sample_response" in category:
                context_parts.append(f"Sample response:\n{category['sample_response']}")

            for q_text in category.get("questions", []):
                prompt_parts = context_parts + [q_text]
                prompt = "\n\n".join(prompt_parts).strip()
                questions.append(
                    {
                        "id": qid,
                        "category": f"{section_name} | {cat_name}",
                        "category_index": cat_idx,
                        "text": prompt,
                    }
                )
                qid += 1
                cat_idx += 1

    if not questions:
        raise ValueError("No questions found in dataset.json. Check the structure.")
    return questions


def load_questions(path: str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Provide a flat list of questions or the dataset.json structure."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Accept either pre-flattened list or the provided dataset format
    if isinstance(data, list):
        counts = {}
        for q in data:
            if "id" not in q or "category" not in q or "text" not in q:
                raise ValueError("Each question must have id, category, text fields.")
            if "category_index" not in q:
                counts[q["category"]] = counts.get(q["category"], 0) + 1
                q["category_index"] = counts[q["category"]]
        return data

    if isinstance(data, dict) and "sections" in data:
        return flatten_dataset(data)

    raise ValueError(
        "Unrecognized questions format. Expect a list of {'id','category','text'} "
        "or the dataset.json structure with sections/categories/questions."
    )


# ----------------------------------------------------------------------
# LLM CALL - LOCAL HF (CUDA)
# ----------------------------------------------------------------------


@lru_cache(maxsize=None)
def _select_dtype():
    """Pick a safe dtype for the current GPU."""
    if not torch.cuda.is_available():
        return torch.float32
    major, minor = torch.cuda.get_device_capability()
    # Consumer GPUs like RTX 2060 do not support bfloat16 efficiently
    if major < 8:  # pre-Ampere
        return torch.float16
    return torch.bfloat16


@lru_cache(maxsize=None)
def _load_local_pipeline(model_id: str):
    """Load a local HF model on GPU once and cache the pipeline."""
    token = os.getenv("HUGGINGFACE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)

    dtype = _select_dtype()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device,
        token=token,
    )

    # Ensure EOS/PAD exists for generation loop
    if tokenizer.eos_token is None and tokenizer.pad_token is not None:
        tokenizer.eos_token = tokenizer.pad_token
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map=device,
        torch_dtype=dtype,
    )


def call_llm(model_cfg: dict, prompt: str, max_tokens: int = 512) -> str:
    """
    Call a local Hugging Face model on your GPU. Requires:
    - torch with CUDA support
    - transformers
    - A GPU with enough VRAM for the chosen model
    """
    if model_cfg.get("provider") != "local-hf":
        raise NotImplementedError(f"Provider '{model_cfg.get('provider')}' not implemented.")

    text_gen = _load_local_pipeline(model_cfg["model_id"])
    outputs = text_gen(
        prompt,
        max_new_tokens=max_tokens,
        do_sample=False,
        return_full_text=False,
        pad_token_id=text_gen.tokenizer.pad_token_id or text_gen.tokenizer.eos_token_id,
        eos_token_id=text_gen.tokenizer.eos_token_id,
    )
    return outputs[0]["generated_text"]


# ----------------------------------------------------------------------
# EXPERIMENT LOOP
# ----------------------------------------------------------------------


def run_experiment():
    questions = load_questions(QUESTIONS_PATH)

    question_limit = os.getenv("QUESTION_LIMIT")
    if question_limit:
        try:
            limit = int(question_limit)
            questions = questions[:limit]
        except ValueError:
            pass

    model_filter = os.getenv("MODEL_FILTER")
    active_models = (
        [m for m in MODELS if m["name"] in model_filter.split(",")]
        if model_filter
        else MODELS
    )
    if not active_models:
        raise ValueError("No models selected. Check MODEL_FILTER or MODELS list.")

    # Prepare results file
    results_path = Path(RESULTS_CSV)
    if results_path.exists():
        df_results = pd.read_csv(results_path)
        expected_cols = [
            "model_name",
            "category",
            "category_question_index",
            "energy_wh",
            "avg_power_w",
        ]
        if list(df_results.columns) != expected_cols:
            df_results = pd.DataFrame(columns=expected_cols)
    else:
        df_results = pd.DataFrame(
            columns=[
                "model_name",
                "category",
                "category_question_index",
                "energy_wh",
                "avg_power_w",
            ]
        )

    # EmissionsTracker in task mode for per-query measurements
    tracker = EmissionsTracker(
        project_name="llm_inference_energy",
        measure_power_secs=1,  # sampling interval; you can tweak
        output_dir=".",
        save_to_file=False,    # we handle CSV ourselves
        tracking_mode="process",
        gpu_ids=[0],
        force_cpu_power=CPU_POWER_W,
        force_ram_power=RAM_POWER_W,
        pue=PUE,
    )

    try:
        tracker.start()  # start scheduler once

        for model in active_models:
            print(f"\n=== Running model: {model['name']} ({model['model_id']}) ===")

            for q in questions:
                task_name = f"{model['name']}-q{q['id']}"
                print(f"  -> {task_name}")

                prompt = q["text"]

                # Track this single inference as a CodeCarbon "task"
                tracker.start_task(task_name)
                try:
                    _ = call_llm(model, prompt)
                except Exception as e:
                    _ = f"[ERROR] {e}"
                ed = tracker.stop_task()  # EmissionsData
                if ed is None:
                    energy_wh = None
                    avg_power_w = None
                else:
                    energy_wh = ed.energy_consumed * 1000  # kWh -> Wh
                    duration_sec = ed.duration if ed.duration else 0.0
                    avg_power_w = (
                        energy_wh * 3600 / duration_sec if duration_sec > 0 else None
                    )

                df_results.loc[len(df_results)] = {
                    "model_name": model["name"],
                    "category": q["category"],
                    "category_question_index": q["category_index"],
                    "energy_wh": energy_wh,
                    "avg_power_w": avg_power_w,
                }

                # Save incrementally so you don't lose data if something crashes
                df_results.to_csv(results_path, index=False)

    finally:
        tracker.stop()
        df_results.to_csv(results_path, index=False)
        print(f"\nResults written to {results_path.resolve()}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------


if __name__ == "__main__":
    run_experiment()
