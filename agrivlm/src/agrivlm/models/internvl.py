"""Student wrapper: OpenGVLab/InternVL2_5-1B (InternViT-300M + MLP projector + Qwen2.5-0.5B).

The model ships its own code (``trust_remote_code``). The prompt is built exactly as
its ``chat()`` builds it — the conversation template comes from the model's own module,
and ``<image>`` is replaced by ``<img>`` + 256 ``<IMG_CONTEXT>`` per tile + ``</img>`` —
so training and inference see the same format.
"""
from __future__ import annotations

import importlib
import importlib.util

import torch

from agrivlm.distill.losses import IGNORE_INDEX

from .base import (
    NO_WORDS, YES_WORDS, answer_token_ids, first_token_ids, gather_answer_positions,
    pad_sequences, pick_device, pick_dtype, summarize_generation,
)
from .internvl_image import load_pixel_values

IMG_START, IMG_END, IMG_CONTEXT = "<img>", "</img>", "<IMG_CONTEXT>"
END_OF_TURN = "<|im_end|>"


class InternVLStudent:
    role = "student"

    def __init__(self, model_path: str = "OpenGVLab/InternVL2_5-1B", device: str | None = None,
                 precision: str = "bf16", max_tiles: int = 6, freeze_vision: bool = True,
                 gradient_checkpointing: bool = False, train: bool = False,
                 use_flash_attn: bool | None = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = pick_device(device)
        self.precision = precision
        self.dtype = pick_dtype(precision, self.device)
        self.max_tiles = max_tiles
        kwargs = dict(trust_remote_code=True, low_cpu_mem_usage=True)
        if use_flash_attn is None:
            use_flash_attn = self.device.type == "cuda" and importlib.util.find_spec("flash_attn") is not None
        kwargs["use_flash_attn"] = use_flash_attn
        if precision in {"int8", "int4"}:
            if self.device.type != "cuda":
                raise ValueError("int8/int4 loading uses bitsandbytes and needs a CUDA GPU")
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=precision == "int8", load_in_4bit=precision == "int4",
                bnb_4bit_compute_dtype=self.dtype, bnb_4bit_quant_type="nf4",
                llm_int8_skip_modules=["vision_model", "mlp1", "lm_head"])
            kwargs["device_map"] = {"": self.device.index or 0}
            kwargs["torch_dtype"] = self.dtype
        else:
            # Training keeps fp32 master weights and autocasts to bf16.
            kwargs["torch_dtype"] = torch.float32 if train else self.dtype
        self.model = AutoModel.from_pretrained(model_path, **kwargs)
        if "device_map" not in kwargs:
            self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,
                                                       use_fast=False)
        # Images go in at the vision tower's weight dtype: fp32 when training (autocast then
        # runs the maths in bf16), the compute dtype otherwise.
        self.input_dtype = next(self.model.vision_model.parameters()).dtype
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT)
        self._get_conv_template = importlib.import_module(
            type(self.model).__module__).get_conv_template
        self.eos_id = self.tokenizer.convert_tokens_to_ids(END_OF_TURN)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_id
        self.yes_ids = first_token_ids(self.tokenizer, YES_WORDS)
        self.no_ids = first_token_ids(self.tokenizer, NO_WORDS)
        self.num_image_token = self.model.num_image_token

        if freeze_vision:
            for p in self.model.vision_model.parameters():
                p.requires_grad_(False)
        if gradient_checkpointing:
            self.model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.language_model.config.use_cache = False
        self.model.train(train)

    # ------------------------------------------------------------------ prompts
    def build_prompt(self, question: str, history, num_tiles: int) -> str:
        template = self._get_conv_template(self.model.template)
        template.system_message = self.model.system_message
        turns = [list(h) for h in (history or [])] + [[question, None]]
        for i, (q, a) in enumerate(turns):
            if i == 0:
                q = "<image>\n" + q
            template.append_message(template.roles[0], q)
            template.append_message(template.roles[1], a)
        prompt = template.get_prompt()
        image_tokens = IMG_START + IMG_CONTEXT * self.num_image_token * num_tiles + IMG_END
        return prompt.replace("<image>", image_tokens, 1)

    def encode(self, row: dict, with_answer: bool = True) -> dict:
        pixel_values = load_pixel_values(row["image"], max_num=self.max_tiles)
        prompt = self.build_prompt(row["question"], row.get("history"), pixel_values.shape[0])
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        answer_ids = answer_token_ids(self.tokenizer, row["answer"], END_OF_TURN) if with_answer else []
        ids = torch.cat([prompt_ids, torch.tensor(answer_ids, dtype=torch.long)])
        labels = torch.cat([torch.full_like(prompt_ids, IGNORE_INDEX),
                            torch.tensor(answer_ids, dtype=torch.long)])
        return {"id": row.get("id"), "input_ids": ids, "labels": labels, "answer_ids": answer_ids,
                "pixel_values": pixel_values, "prompt_len": prompt_ids.numel()}

    def collate(self, encoded: list[dict]) -> dict:
        pixel_values = torch.cat([e["pixel_values"] for e in encoded])
        input_ids = pad_sequences([e["input_ids"] for e in encoded], self.pad_id)
        labels = pad_sequences([e["labels"] for e in encoded], IGNORE_INDEX)
        lengths = torch.tensor([e["input_ids"].numel() for e in encoded])
        attention_mask = (torch.arange(input_ids.shape[1])[None] < lengths[:, None]).long()
        return {
            "pixel_values": pixel_values.to(self.device, self.input_dtype),
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
            "labels": labels.to(self.device),
        }

    # ------------------------------------------------------------------ forward
    def _input_embeds(self, batch: dict) -> torch.Tensor:
        """Text embeddings with the image tokens replaced by projected ViT features
        (the same merge InternVLChatModel.forward performs)."""
        embed = self.model.language_model.get_input_embeddings()
        input_ids = batch["input_ids"]
        embeds = embed(input_ids)
        vit = self.model.extract_feature(batch["pixel_values"])
        b, n, c = embeds.shape
        flat = embeds.reshape(b * n, c).clone()
        selected = input_ids.reshape(-1) == self.model.img_context_token_id
        flat[selected] = vit.reshape(-1, c).to(flat.dtype)
        return flat.reshape(b, n, c)

    def answer_logits(self, batch: dict):
        """Logits at answer positions only: the LM head runs on ~La tokens, not N."""
        lm = self.model.language_model
        hidden = lm.model(inputs_embeds=self._input_embeds(batch),
                          attention_mask=batch["attention_mask"], use_cache=False).last_hidden_state
        states, labels, mask = gather_answer_positions(hidden, batch["labels"])
        return lm.lm_head(states), labels, mask

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(self, row: dict, max_new_tokens: int = 128) -> dict:
        enc = self.encode(row, with_answer=False)
        batch = self.collate([enc])
        out = self.model.generate(
            pixel_values=batch["pixel_values"], input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"], max_new_tokens=max_new_tokens,
            do_sample=False, eos_token_id=self.eos_id, pad_token_id=self.pad_id,
            output_logits=True, return_dict_in_generate=True)
        new_ids = out.sequences[0]
        if new_ids.numel() > len(out.logits):  # some versions also return the prompt
            new_ids = new_ids[-len(out.logits):]
        logits = [step[0] for step in out.logits]
        return summarize_generation(new_ids, logits, self.tokenizer, [self.eos_id],
                                    self.yes_ids, self.no_ids)

    def save(self, out_dir: str) -> None:
        """Save in bf16 (half the disk of the fp32 training weights)."""
        state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v
                 for k, v in self.model.state_dict().items()}
        self.model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)
        self.tokenizer.save_pretrained(out_dir)
