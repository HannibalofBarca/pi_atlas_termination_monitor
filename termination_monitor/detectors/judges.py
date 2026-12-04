"""VLM-as-judge detectors (M6 Guardian, M7 Qwen), as evaluated (pi_atlas/tools/eval_rollouts_judge.py).

    from termination_monitor.detectors.judges import GuardianJudge, QwenJudge
    judge = GuardianJudge()                      # or QwenJudge()
    sig = judge(task, subtask, first_frames, now_frames)
    # first_frames / now_frames: {"zed_left": .., "left_gripper": .., "right_gripper": ..} RGB images (PIL or uint8),
    # taken at the start of the subtask and now
    # -> {"answer": 1 (True: subtask done) | 0 (False) | -1 (unparsed), "category": str, "raw": str}

Both use Guardian's execution-verification prompt (three viewpoints, "vanilla": answer + category, no reasoning) from
the Guardian-FailCot repo (GUARDIAN_REPO, default ~/git/Guardian-FailCot): front = zed_left, left / right = the wrist
cameras, first frames then current frames. Frames as recorded (640x360 in the eval). Greedy decoding.
Guardian: paulpacaud/guardian-vanilla (InternVL3-8B fine-tune) through the repo's bundled InternVL code, its own
preprocessing (448 px, one tile per image) and chat template. Qwen: Qwen/Qwen3.8-27B (BF16) in vLLM, thinking off,
output constrained to Guardian's exact answer/category strings (unconstrained it answers in prose).
Online: asynchronous, a new call as soon as the previous one returns; the output's time is when the call returned.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

GUARDIAN_REPO = Path(os.environ.get("GUARDIAN_REPO", Path.home() / "git/Guardian-FailCot"))
CAMS = ("zed_left", "left_gripper", "right_gripper")  # front, left, right


def prompt_template() -> str:
    sys.path.insert(0, str(GUARDIAN_REPO))
    from examples.utils.prompts import EXECUTION_IMAGE_PROMPTS, EXECUTION_INSTRUCTION
    return EXECUTION_IMAGE_PROMPTS["three_viewpoints"] + " " + EXECUTION_INSTRUCTION["vanilla"]


def question(template: str, task: str, subtask: str) -> str:
    task = re.sub(r"^[A-Z]\d+:\s*", "", task)  # protocol ids ("C1: ...") are not task text
    return template.replace("{TASK}", task.rstrip(".").lower()).replace("{SUBTASK}", subtask)


def parse(text: str) -> tuple[int, str]:
    a = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    c = re.search(r"<category>\s*(.*?)\s*</category>", text, re.S)
    ans = -1
    if a:
        v = a.group(1).strip().lower()
        ans = 1 if v.startswith("true") else 0 if v.startswith("false") else -1
    return ans, (c.group(1).strip() if c else "")


def _pil(x):
    return x if isinstance(x, Image.Image) else Image.fromarray(np.asarray(x, np.uint8)).convert("RGB")


class _Judge:
    def __init__(self):
        self.template = prompt_template()

    def __call__(self, task: str, subtask: str, first_frames: dict, now_frames: dict) -> dict:
        return self.batch([(task, subtask, first_frames, now_frames)])[0]

    def batch(self, calls) -> list[dict]:
        samples = [([_pil(f[c]) for c in CAMS] + [_pil(n[c]) for c in CAMS], question(self.template, t, s))
                   for t, s, f, n in calls]
        out = []
        for raw in self._generate(samples):
            ans, cat = parse(raw)
            out.append({"answer": ans, "category": cat, "raw": raw})
        return out


class GuardianJudge(_Judge):
    def __init__(self, model_id: str = "paulpacaud/guardian-vanilla"):
        super().__init__()
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from examples.utils.helpers import build_transform, dynamic_preprocess
        from InternVL.internvl_chat.internvl.conversation import get_conv_template
        from InternVL.internvl_chat.internvl.model.internvl_chat import InternVLChatModel
        try:
            import flash_attn  # noqa: F401
            fa = True
        except ImportError:
            fa = False
        self.torch, self.dyn, self.tf, self.get_conv_template = torch, dynamic_preprocess, build_transform(input_size=448), get_conv_template
        path = snapshot_download(model_id)  # weights only; the model code is the repo's bundled InternVL
        self.model = InternVLChatModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                       use_flash_attn=fa).eval().cuda()
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        self.tok.padding_side = "left"
        self.model.img_context_token_id = self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.eos = self.tok.convert_tokens_to_ids(self.get_conv_template(self.model.template).sep.strip())

    def _generate(self, batch):
        pix, queries = [], []
        for images, q in batch:
            n_list = []
            for im in images:
                tiles = self.dyn(im, image_size=448, use_thumbnail=self.model.config.use_thumbnail, max_num=1)
                pix += [self.tf(x) for x in tiles]
                n_list.append(len(tiles))
            t = self.get_conv_template(self.model.template)
            t.system_message = self.model.system_message
            t.append_message(t.roles[0], q)
            t.append_message(t.roles[1], None)
            p = t.get_prompt()
            for n in n_list:
                p = p.replace("<image>", "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token * n + "</img>", 1)
            queries.append(p)
        torch = self.torch
        enc = self.tok(queries, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = self.model.generate(pixel_values=torch.stack(pix).to(torch.bfloat16).cuda(),
                                      input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(),
                                      max_new_tokens=128, do_sample=False, num_beams=1, eos_token_id=self.eos)
        return self.tok.batch_decode(out, skip_special_tokens=True)


class QwenJudge(_Judge):
    def __init__(self, model: str = "Qwen/Qwen3.8-27B", **llm_kw):
        super().__init__()
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        kw = dict(model=model, tensor_parallel_size=1, max_model_len=16384, max_num_seqs=64,
                  limit_mm_per_prompt={"image": 6}, gpu_memory_utilization=0.9, trust_remote_code=True) | llm_kw
        try:  # hybrid Gated-DeltaNet: avoid the FlashInfer JIT prefill (needs nvcc)
            self.llm = LLM(**kw, gdn_prefill_backend="triton")
        except TypeError:
            self.llm = LLM(**kw)
        cats = re.findall(r"'([^']+)'", self.template.split("among: [")[1].split("]")[0])
        choice = [f"<answer> {a} </answer> <category> {c} </category>" for a in ("True", "False") for c in cats]
        self.sp = SamplingParams(temperature=0.0, max_tokens=128, structured_outputs=StructuredOutputsParams(choice=choice))

    @staticmethod
    def _b64(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _generate(self, batch):
        msgs = []
        for images, q in batch:
            content = []
            for j, part in enumerate(q.split("<image>")):
                if part.strip():
                    content.append({"type": "text", "text": part})
                if j < len(images):
                    content.append({"type": "image_url", "image_url": {"url": self._b64(images[j])}})
            msgs.append([{"role": "user", "content": content}])
        outs = self.llm.chat(msgs, self.sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        return [o.outputs[0].text for o in outs]
