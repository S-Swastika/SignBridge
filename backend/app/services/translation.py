"""Utterance segmentation and baseline bidirectional ISL <-> English/Hindi translation."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field


_COMMON_HINDI_GLOSSES: dict[str, str] = {
    "hello": "नमस्ते",
    "good morning": "सुप्रभात",
    "good afternoon": "शुभ दोपहर",
    "good evening": "शुभ संध्या",
    "good night": "शुभ रात्रि",
    "thank you": "धन्यवाद",
    "sorry": "माफ़ कीजिए",
    "please": "कृपया",
    "yes": "हाँ",
    "no": "नहीं",
    "help": "मदद",
    "doctor": "डॉक्टर",
    "hospital": "अस्पताल",
    "water": "पानी",
    "food": "खाना",
    "home": "घर",
    "school": "स्कूल",
    "teacher": "शिक्षक",
    "student": "छात्र",
    "mother": "माँ",
    "father": "पिता",
    "brother": "भाई",
    "sister": "बहन",
    "friend": "दोस्त",
    "i": "मैं",
    "me": "मुझे",
    "you": "आप",
    "we": "हम",
    "today": "आज",
    "tomorrow": "कल",
    "yesterday": "बीता हुआ कल",
    "accident": "दुर्घटना",
    "pain": "दर्द",
    "call": "कॉल",
    "stop": "रुकिए",
    "wait": "इंतज़ार कीजिए",
    "understand": "समझ",
    "need": "ज़रूरत",
}

_STOPWORDS_ENGLISH = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "to", "of", "for", "do", "does"}
_SYNONYM_TO_VOCAB = {
    "hi": "hello",
    "hey": "hello",
    "thanks": "thank you",
    "mom": "mother",
    "dad": "father",
    "need": "wanted",
    "want": "wanted",
    "ok": "okay",
    "bye": "goodbye",
    "house": "home",
    "road": "street or road",
    "street": "street or road",
    "kids": "child",
    "children": "child",
    "docs": "doctor",
    "meds": "medicine",
}


class TranslationService:
    """Orchestrates ISL gloss <-> English/Hindi conversion until neural ai/translation models are wired."""

    def __init__(self, supported_words: list[str] | set[str]) -> None:
        self.supported_words = {w.strip().lower() for w in supported_words if w.strip()}

    def gloss_to_text(
        self,
        glosses: list[str],
        target_language: str = "English",
        custom_dictionary: dict[str, str] | None = None,
    ) -> dict[str, str]:
        cleaned = [g.strip().lower() for g in glosses if g and g.strip()]
        if not cleaned:
            return {
                "english_text": "",
                "hindi_text": "",
                "translated_text": "",
                "source": "rule-based-baseline",
            }

        custom = {k.strip().lower(): v.strip() for k, v in (custom_dictionary or {}).items() if v.strip()}
        english_tokens = [custom.get(tok, tok) for tok in cleaned]
        english_text = " ".join(english_tokens)
        english_text = english_text[0].upper() + english_text[1:] if english_text else ""

        hindi_tokens = [
            custom.get(tok, _COMMON_HINDI_GLOSSES.get(tok, tok))
            for tok in cleaned
        ]
        hindi_text = " ".join(hindi_tokens)

        translated = hindi_text if target_language == "Hindi" else english_text
        return {
            "english_text": english_text,
            "hindi_text": hindi_text,
            "translated_text": translated,
            "source": "rule-based-baseline",
        }

    def text_to_isl_sequence(self, text: str, source_language: str = "English") -> dict[str, object]:
        normalized = re.sub(r"[^\w\s]", " ", text.lower())
        raw_tokens = [t for t in normalized.split() if t]

        # Match multi-word glosses first (e.g., "thank you", "good morning").
        glosses: list[str] = []
        idx = 0
        while idx < len(raw_tokens):
            matched = None
            if idx + 1 < len(raw_tokens):
                bigram = f"{raw_tokens[idx]} {raw_tokens[idx + 1]}"
                if bigram in self.supported_words:
                    matched = bigram
                    idx += 2
            if matched is None:
                tok = raw_tokens[idx]
                idx += 1
                if tok in _STOPWORDS_ENGLISH and tok not in self.supported_words:
                    continue
                mapped = _SYNONYM_TO_VOCAB.get(tok, tok)
                matched = mapped
            glosses.append(matched)

        supported = [g for g in glosses if g in self.supported_words]
        unsupported = [g for g in glosses if g not in self.supported_words]
        avatar_cues = [
            {
                "index": i,
                "gloss": gloss,
                "supported": gloss in self.supported_words,
                "duration_ms": 1100 if gloss in self.supported_words else 700,
                "fallback": "fingerspell" if gloss not in self.supported_words else "clip",
            }
            for i, gloss in enumerate(glosses)
        ]
        return {
            "text": text,
            "source_language": source_language,
            "isl_glosses": glosses,
            "supported_glosses": supported,
            "unsupported_tokens": unsupported,
            "avatar_cues": avatar_cues,
        }


@dataclass
class UtteranceSegmenter:
    """Segments continuous recognized word tokens into utterances separated by signing pauses."""

    pause_frames: int = 8
    utterance_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tokens: list[str] = field(default_factory=list)
    idle_frames: int = 0

    def add_token(self, token: str) -> dict[str, object]:
        cleaned = token.strip().lower()
        self.idle_frames = 0
        if cleaned and (not self.tokens or self.tokens[-1] != cleaned):
            self.tokens.append(cleaned)
        return self._snapshot(is_final=False)

    def mark_idle(self) -> dict[str, object] | None:
        if not self.tokens:
            self.idle_frames = 0
            return None
        self.idle_frames += 1
        if self.idle_frames >= self.pause_frames:
            return self.flush()
        return None

    def flush(self) -> dict[str, object] | None:
        if not self.tokens:
            self.idle_frames = 0
            return None
        snapshot = self._snapshot(is_final=True)
        self.utterance_id = uuid.uuid4().hex[:12]
        self.tokens = []
        self.idle_frames = 0
        return snapshot

    def reset(self) -> None:
        self.utterance_id = uuid.uuid4().hex[:12]
        self.tokens = []
        self.idle_frames = 0

    def _snapshot(self, is_final: bool) -> dict[str, object]:
        return {
            "utterance_id": self.utterance_id,
            "utterance_tokens": list(self.tokens),
            "utterance_text": " ".join(self.tokens),
            "utterance_final": is_final,
        }
