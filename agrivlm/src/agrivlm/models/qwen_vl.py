"""Teacher wrapper: Qwen/Qwen2.5-VL-7B-Instruct, optionally with a LoRA adapter.

The prompt uses the processor's own chat template; the image goes into the first user
turn. Image resolution is capped with ``max_pixels`` (Qwen2.5-VL turns every 28x28
pixel block into one token), which is what keeps a 7B teacher plus activations inside
one 40 GB MIG slice.
"""
from __future__ import annotations

import importlib.util

import torch
from PIL import Image

from agrivlm.distill.losses import IGNORE_INDEX

from .base import (
    NO_WORDS, YES_WORDS, answer_token_ids, first_token_ids, gather_answer_positions,
    pad_sequences, pick_device, pick_dtype, summarize_generation,
)

END_OF_TURN = "<|im_end|>"
# LoRA only on the language model: vision blocks are named "blocks.N", text layers "layers.N".
LORA_TARGETS = r".*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


class QwenVLTeacher:
    role = "teacher"

    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct", lora_path: str | None = None,
                 device: str | None = None, precision: str = "bf16",
                 min_pixels: int = 128 * 28 * 28, max_pixels: int = 512 * 28 * 28,
                 merge_lora: bool = True, attn_implementation: str | None = None):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = pick_device(device)
        self.dtype = pick_dtype(precision, self.device)
        if attn_implementation is None:
            attn_implementation = ("flash_attention_2" if self.device.type == "cuda"
                                   and importlib.util.find_spec("flash_attn") else "sdpa")
        kwargs = dict(torch_dtype=self.dtype, attn_implementation=attn_implementation,
                      low_cpu_mem_usage=True)
        if precision in {"int8", "int4"}:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=precision == "int8", load_in_4bit=precision == "int4",
                bnb_4bit_compute_dtype=self.dtype, bnb_4bit_quant_type="nf4")
            kwargs["device_map"] = {"": self.device.index or 0}
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
        if "device_map" not in kwargs:
            self.model.to(self.device)
        if lora_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            if merge_lora:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=min_pixels,
                                                       max_pixels=max_pixels)
        self.tokenizer = self.processor.tokenizer
        self.eos_ids = [self.tokenizer.convert_tokens_to_ids(END_OF_TURN)]
        if self.tokenizer.eos_token_id is not None and self.tokenizer.eos_token_id not in self.eos_ids:
            self.eos_ids.append(self.tokenizer.eos_token_id)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_ids[0]
        self.yes_ids = first_token_ids(self.tokenizer, YES_WORDS)
        self.no_ids = first_token_ids(self.tokenizer, NO_WORDS)

    # ------------------------------------------------------------------ LoRA training
    def add_lora(self, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                 gradient_checkpointing: bool = True) -> None:
        from peft import LoraConfig, get_peft_model
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
            self.model.config.use_cache = False
        config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                            target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, config)
        self.model.print_trainable_parameters()
        self.model.train()

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save(self, out_dir: str) -> None:
        """Saves only the LoRA adapter (tens of MB) when one is attached."""
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)

    # ------------------------------------------------------------------ prompts
    def messages(self, question: str, history) -> list[dict]:
        msgs = []
        turns = [list(h) for h in (history or [])] + [[question, None]]
        for i, (q, a) in enumerate(turns):
            content = ([{"type": "image"}] if i == 0 else []) + [{"type": "text", "text": q}]
            msgs.append({"role": "user", "content": content})
            if a is not None:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
        return msgs

    def encode(self, row: dict, with_answer: bool = True) -> dict:
        prompt = self.processor.apply_chat_template(
            self.messages(row["question"], row.get("history")), tokenize=False,
            add_generation_prompt=True)
        image = Image.open(row["image"]).convert("RGB")
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        prompt_ids = inputs["input_ids"][0]
        answer_ids = answer_token_ids(self.tokenizer, row["answer"], END_OF_TURN) if with_answer else []
        ans = torch.tensor(answer_ids, dtype=torch.long)
        return {"id": row.get("id"), "input_ids": torch.cat([prompt_ids, ans]),
                "labels": torch.cat([torch.full_like(prompt_ids, IGNORE_INDEX), ans]),
                "answer_ids": answer_ids, "pixel_values": inputs["pixel_values"],
                "image_grid_thw": inputs["image_grid_thw"], "prompt_len": prompt_ids.numel()}

    def collate(self, encoded: list[dict]) -> dict:
        input_ids = pad_sequences([e["input_ids"] for e in encoded], self.pad_id)
        labels = pad_sequences([e["labels"] for e in encoded], IGNORE_INDEX)
        lengths = torch.tensor([e["input_ids"].numel() for e in encoded])
        attention_mask = (torch.arange(input_ids.shape[1])[None] < lengths[:, None]).long()
        return {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            "labels": labels.to(self.device),
            "pixel_values": torch.cat([e["pixel_values"] for e in encoded]).to(self.device, self.dtype),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encoded]).to(self.device),
        }

    def answer_logits(self, batch: dict):
        out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         pixel_values=batch["pixel_values"],
                         image_grid_thw=batch["image_grid_thw"], use_cache=False)
        return gather_answer_positions(out.logits, batch["labels"])

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(self, row: dict, max_new_tokens: int = 128) -> dict:
        enc = self.encode(row, with_answer=False)
        batch = self.collate([enc])
        out = self.model.generate(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"], image_grid_thw=batch["image_grid_thw"],
            max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
            top_k=None, eos_token_id=self.eos_ids, pad_token_id=self.pad_id,
            output_logits=True, return_dict_in_generate=True)
        new_ids = out.sequences[0, batch["input_ids"].shape[1]:]
        logits = [step[0] for step in out.logits]
        return summarize_generation(new_ids, logits, self.tokenizer, self.eos_ids,
                                    self.yes_ids, self.no_ids)
