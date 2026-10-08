"""Model wrappers. Heavy imports (transformers, peft) happen only when a model is built,
so the analysis code and tests run on a laptop without them."""
from .base import gather_answer_positions, pick_device, pick_dtype, summarize_generation


def load_model(role: str, path: str | None = None, **kwargs):
    """``role`` = "student" (InternVL2.5-1B) or "teacher" (Qwen2.5-VL-7B)."""
    if role == "student":
        from .internvl import InternVLStudent
        return InternVLStudent(path or "OpenGVLab/InternVL2_5-1B", **kwargs)
    if role == "teacher":
        from .qwen_vl import QwenVLTeacher
        return QwenVLTeacher(path or "Qwen/Qwen2.5-VL-7B-Instruct", **kwargs)
    raise ValueError(f"role must be 'student' or 'teacher', got {role!r}")


__all__ = ["load_model", "gather_answer_positions", "pick_device", "pick_dtype",
           "summarize_generation"]
