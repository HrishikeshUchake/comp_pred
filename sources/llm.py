import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sources.complexity_expr import extract_json_object, normalize_expr


@dataclass
class LLMResult:
    prediction: str
    explanation: str
    raw_json: Dict[str, Any]
    raw_text: str


class PromptCache:
    def __init__(self, path: str) -> None:
        self.path = path
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def get(self, key: str) -> Optional[str]:
        conn = sqlite3.connect(self.path)
        try:
            cur = conn.execute("SELECT value FROM cache WHERE key = ?", (key,))
            row = cur.fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def set(self, key: str, value: str) -> None:
        conn = sqlite3.connect(self.path)
        try:
            conn.execute(
                "INSERT OR REPLACE INTO cache(key, created_at, value) VALUES (?, ?, ?)",
                (key, time.time(), value),
            )
            conn.commit()
        finally:
            conn.close()


class HFLocalLLMJudge:
    def __init__(
        self,
        *,
        model_id: str,
        trust_remote_code: bool,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        seed: int,
        cache_db_path: str,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.seed = int(seed)
        self.cache = PromptCache(cache_db_path)

        torch.manual_seed(self.seed)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code, use_fast=False)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
            torch_dtype="auto",
            device_map="auto",
        )
        self.model.eval()

    def _cache_key(self, prompt: str) -> str:
        h = hashlib.sha256(prompt.encode("utf-8", errors="replace")).hexdigest()
        return f"{self.model_id}:{h}"

    def _format_prompt(self, system: str, user: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return f"{system}\n\n{user}\n"

    def _generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        do_sample = self.temperature > 0.0
        gen = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            temperature=max(self.temperature, 1e-6) if do_sample else None,
            top_p=self.top_p if do_sample else None,
            repetition_penalty=self.repetition_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        out = self.tokenizer.decode(gen[0], skip_special_tokens=True)
        return out

    def call_json(self, *, system: str, user: str) -> LLMResult:
        prompt = self._format_prompt(system, user)
        key = self._cache_key(prompt)

        cached = self.cache.get(key)
        if cached is not None:
            raw_text = cached
        else:
            raw_text = self._generate(prompt)
            self.cache.set(key, raw_text)

        parsed = self._parse_json(raw_text)
        return parsed

    def _parse_json(self, raw_text: str) -> LLMResult:
        split_res = raw_text.split("ONLY JSON")[-1]
        js = extract_json_object(split_res)
        if js is None:
            js = raw_text.strip()

        data: Dict[str, Any] = {}
        try:
            data = json.loads(js)
        except Exception:
            # second attempt
            js2 = extract_json_object(raw_text.replace("\n", " "))
            if js2:
                try:
                    data = json.loads(js2)
                except Exception:
                    data = {}

        pred = normalize_expr(str(data.get("prediction", "constant")))
        expl = str(data.get("explanation", "")).strip()

        if not expl:
            expl = "No explanation parsed; treated conservatively."

        return LLMResult(
            prediction=pred,
            explanation=expl,
            raw_json=data if isinstance(data, dict) else {},
            raw_text=raw_text,
        )
