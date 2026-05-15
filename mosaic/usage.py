from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class UsageSession:
    embed_tokens: int = 0
    vision_input_tokens: int = 0
    vision_output_tokens: int = 0
    api_calls: int = 0

    def cost(self, embed_cpm: float, vision_in_cpm: float, vision_out_cpm: float) -> float:
        return (
            self.embed_tokens / 1_000_000 * embed_cpm
            + self.vision_input_tokens / 1_000_000 * vision_in_cpm
            + self.vision_output_tokens / 1_000_000 * vision_out_cpm
        )


@dataclass
class UsageRecord:
    total: UsageSession = field(default_factory=UsageSession)
    sessions: list[dict] = field(default_factory=list)


class UsageTracker:
    def __init__(self, path: Path, embed_cpm: float, vision_in_cpm: float, vision_out_cpm: float):
        self._path = path
        self._embed_cpm = embed_cpm
        self._vision_in_cpm = vision_in_cpm
        self._vision_out_cpm = vision_out_cpm
        self._session = UsageSession()
        self._record = self._load()

    def _load(self) -> UsageRecord:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text())
                total = UsageSession(**raw.get("total", {}))
                return UsageRecord(total=total, sessions=raw.get("sessions", []))
            except Exception:
                pass
        return UsageRecord()

    def track_embed(self, tokens: int) -> None:
        self._session.embed_tokens += tokens
        self._session.api_calls += 1

    def track_vision(self, input_tokens: int, output_tokens: int) -> None:
        self._session.vision_input_tokens += input_tokens
        self._session.vision_output_tokens += output_tokens
        self._session.api_calls += 1

    def session_cost(self) -> float:
        return self._session.cost(self._embed_cpm, self._vision_in_cpm, self._vision_out_cpm)

    def total_cost(self) -> float:
        return self._record.total.cost(self._embed_cpm, self._vision_in_cpm, self._vision_out_cpm)

    def flush(self) -> None:
        t = self._record.total
        t.embed_tokens += self._session.embed_tokens
        t.vision_input_tokens += self._session.vision_input_tokens
        t.vision_output_tokens += self._session.vision_output_tokens
        t.api_calls += self._session.api_calls
        self._record.sessions.append(asdict(self._session))
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps({
            "total": asdict(t),
            "sessions": self._record.sessions[-50:],  # keep last 50 sessions
        }, indent=2))
        self._session = UsageSession()

    def reset(self) -> None:
        self._record = UsageRecord()
        self._session = UsageSession()
        if self._path.exists():
            self._path.unlink()

    def summary(self) -> dict:
        return {
            "session": asdict(self._session),
            "session_cost_usd": round(self.session_cost(), 6),
            "total": asdict(self._record.total),
            "total_cost_usd": round(self.total_cost(), 6),
        }
