from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
import re
from threading import RLock
from typing import Mapping


@dataclass(frozen=True)
class ConnectionSpec:
    id: str
    label: str
    variables: tuple[str, ...]
    #: What stops working without it, in the operator's words.
    note: str


CONNECTIONS: tuple[ConnectionSpec, ...] = (
    ConnectionSpec(
        "tickflow", "TickFlow", ("TICKFLOW_API_KEY",),
        "从网页下载日行情、录制实时报价。",
    ),
    ConnectionSpec(
        "hithink", "同花顺 Fuyao", ("HITHINK_FINANCE_API_KEY",),
        "市场情报和个股图表的实时数据来源。没有它，这两页只有本机的日行情，看不到实时价格、估值、板块概念、财务和基金。",
    ),
    ConnectionSpec(
        "openai", "OpenAI", ("OPENAI_API_KEY",),
        "让语言模型提出候选因子，不参与下单。还要在启动前设 QUANTAGENT_LLM_PROVIDER=openai，否则不会用到。",
    ),
)

#: Names that say they hold a secret. ``…_KEY_ENV`` holds the name of a variable instead.
_SECRET = re.compile(r"(?:^|_)(?:(?:API)?KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|CREDENTIALS?)(?:$|_(?!ENV$))", re.IGNORECASE)


def holds_secret(name: str) -> bool:
    """Whether a job must not inherit this variable. It only gets what its command declares."""
    return bool(_SECRET.search(name))


def _other_model_keys() -> set[str]:
    """Where the language model client looks when it is set up for a vendor without a form here."""
    return {"GOOGLE_API_KEY", "google_API_KEY", "GEMINI_API_KEY", os.getenv("QUANTAGENT_LLM_API_KEY_ENV") or "OPENAI_API_KEY"}


class ConnectionManager:
    """Process-memory credential vault for allowlisted research connectors.

    Values are never serialized.  Public payloads contain only source and a
    short one-way fingerprint so the UI can distinguish sessions without
    learning the secret.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._session_values: dict[str, str] = {}
        # Providers an operator has explicitly disconnected. Ambient credentials
        # (a repo `.env` is loaded process-wide by the LLM helper, so its keys
        # appear in os.environ for every component) must not silently resurrect
        # a connection the operator just took down — the UI would report the
        # provider as connected and requests would keep being authorised.
        self._disconnected: set[str] = set()

    def list(self) -> list[dict]:
        return [self._public(spec) for spec in CONNECTIONS]

    def connect(self, provider_id: str, credentials: Mapping[str, str]) -> dict:
        spec = self._spec(provider_id)
        unknown = set(credentials) - set(spec.variables)
        if unknown:
            raise ValueError(f"unsupported credential fields: {sorted(unknown)}")
        missing = [name for name in spec.variables if not str(credentials.get(name) or "").strip()]
        if missing:
            raise ValueError(f"missing credential fields: {missing}")
        normalized: dict[str, str] = {}
        for name in spec.variables:
            value = str(credentials[name]).strip()
            if len(value) < 8 or len(value) > 4_096 or any(char in value for char in "\r\n\x00"):
                raise ValueError(f"invalid credential value for {name}")
            normalized[name] = value
        with self._lock:
            self._session_values.update(normalized)
            self._disconnected.discard(spec.id)
        return self._public(spec)

    def disconnect(self, provider_id: str) -> dict:
        spec = self._spec(provider_id)
        with self._lock:
            for name in spec.variables:
                self._session_values.pop(name, None)
            self._disconnected.add(spec.id)
        return self._public(spec)

    def _suppressed_variables(self) -> set[str]:
        """Variables an explicit disconnect has taken out of service."""
        with self._lock:
            disconnected = set(self._disconnected)
        return {
            variable
            for spec in CONNECTIONS
            if spec.id in disconnected
            for variable in spec.variables
        }

    def has_variable(self, name: str) -> bool:
        if name in self._suppressed_variables():
            return False
        with self._lock:
            return bool(self._session_values.get(name) or os.getenv(name))

    def environment_for(self, provider_ids: set[str] | tuple[str, ...]) -> dict[str, str]:
        allowed = {
            variable
            for spec in CONNECTIONS
            if spec.id in provider_ids
            for variable in spec.variables
        }
        if "openai" in provider_ids:
            allowed |= _other_model_keys()
        allowed -= self._suppressed_variables()
        with self._lock:
            session = {name: value for name, value in self._session_values.items() if name in allowed}
        resolved = {
            name: value
            for name in allowed
            if (value := session.get(name) or os.getenv(name))
        }
        return resolved

    def _public(self, spec: ConnectionSpec) -> dict:
        with self._lock:
            session_values = {
                name: self._session_values.get(name)
                for name in spec.variables
                if self._session_values.get(name)
            }
        suppressed = self._suppressed_variables()
        environment_values = {
            name: os.getenv(name)
            for name in spec.variables
            if os.getenv(name) and name not in suppressed
        }
        connected = all(name in session_values or name in environment_values for name in spec.variables)
        source = "session" if connected and all(name in session_values for name in spec.variables) else "environment" if connected else "none"
        fingerprints = {
            name: sha256((session_values.get(name) or environment_values.get(name) or "").encode("utf-8")).hexdigest()[:10]
            for name in spec.variables
            if name in session_values or name in environment_values
        }
        return {
            "id": spec.id,
            "label": spec.label,
            "note": spec.note,
            "variables": list(spec.variables),
            "connected": connected,
            "source": source,
            "fingerprints": fingerprints,
        }

    @staticmethod
    def _spec(provider_id: str) -> ConnectionSpec:
        for spec in CONNECTIONS:
            if spec.id == provider_id:
                return spec
        raise KeyError(provider_id)
