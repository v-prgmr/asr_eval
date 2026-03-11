import torch
import numpy as np
import soundfile as sf
from dataclasses import dataclass, field
from transformers import AutoProcessor

from model import QwenASRGraphed


SAMPLE_RATE     = 16_000
CHUNK_SECONDS   = 30          # model context window
CHUNK_SAMPLES   = SAMPLE_RATE * CHUNK_SECONDS
VAD_THRESHOLD   = 0.4
MIN_SPEECH_MS   = 250
SILENCE_MS      = 400


# ── VAD chunker ───────────────────────────────────────────────────────────────

class VADChunker:
    """
    Wraps silero-vad. Splits raw audio into speech segments.
    Each segment is padded/trimmed to exactly CHUNK_SAMPLES for the model.
    """

    def __init__(self, threshold: float = VAD_THRESHOLD):
        self.model, self.utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
        )
        (
            self.get_speech_ts,
            _,
            self.read_audio,
            *_,
        ) = self.utils

        self.threshold = threshold

    def chunk(self, audio: np.ndarray) -> list[np.ndarray]:
        """
        audio: float32 mono at 16kHz
        returns: list of np arrays, each len == CHUNK_SAMPLES
        """
        audio_t    = torch.from_numpy(audio)
        timestamps = self.get_speech_ts(
            audio_t,
            self.model,
            threshold=self.threshold,
            min_speech_duration_ms=MIN_SPEECH_MS,
            min_silence_duration_ms=SILENCE_MS,
            sampling_rate=SAMPLE_RATE,
        )

        chunks = []
        for ts in timestamps:
            segment = audio[ts["start"] : ts["end"]]
            # pad or trim to model context window
            if len(segment) < CHUNK_SAMPLES:
                segment = np.pad(segment, (0, CHUNK_SAMPLES - len(segment)))
            else:
                segment = segment[:CHUNK_SAMPLES]
            chunks.append(segment)

        return chunks


# ── text merger ───────────────────────────────────────────────────────────────

@dataclass
class TextMerger:
    """
    Very basic LocalAgreement-style merge.
    Keeps a sliding window of previous chunk text and deduplicates
    overlapping suffixes / prefixes across chunks.

    Not perfect — hallucinations at chunk boundaries still happen when
    speech is too short for the 30s context. Known issue.
    """
    _previous: str = field(default="", repr=False)
    _committed: list[str] = field(default_factory=list, repr=False)

    def add(self, text: str) -> str:
        """Add new chunk text. Returns the newly committed portion."""
        text = text.strip()
        if not text:
            return ""

        # find longest suffix of previous that is a prefix of current
        overlap = self._find_overlap(self._previous, text)
        new_part = text[overlap:]

        self._committed.append(new_part)
        self._previous = text
        return new_part

    def flush(self) -> str:
        return " ".join(self._committed).strip()

    @staticmethod
    def _find_overlap(prev: str, curr: str) -> int:
        max_overlap = min(len(prev), len(curr), 120)  # cap search window
        for n in range(max_overlap, 0, -1):
            if prev.endswith(curr[:n]):
                return n
        return 0


# ── streaming asr ─────────────────────────────────────────────────────────────

class StreamingASR:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-ASR-0.6B",
        max_new_tokens: int = 256,
    ):
        self.device        = torch.device("cuda")
        self.dtype         = torch.float16
        self.max_new_tokens = max_new_tokens

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.asr       = QwenASRGraphed(model_id=model_id, dtype=self.dtype)
        self.chunker   = VADChunker()
        self.merger    = TextMerger()

    def _audio_to_mel(self, audio: np.ndarray) -> torch.Tensor:
        feats = self.processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        ).input_features  # (1, 128, 3000)
        return feats.to(self.device, dtype=self.dtype)

    def transcribe_file(self, path: str) -> str:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if sr != SAMPLE_RATE:
            raise ValueError(f"expected 16kHz audio, got {sr}Hz — resample first")

        chunks = self.chunker.chunk(audio)
        if not chunks:
            print("no speech detected")
            return ""

        print(f"{len(chunks)} chunk(s) detected")

        for i, chunk in enumerate(chunks):
            mel        = self._audio_to_mel(chunk)
            enc_out    = self.asr.encode(mel)
            token_ids  = self.asr.decode(enc_out, max_new_tokens=self.max_new_tokens)
            text       = self.processor.decode(token_ids, skip_special_tokens=True)
            committed  = self.merger.add(text)
            print(f"  [{i+1}/{len(chunks)}] {committed}")

        return self.merger.flush()

    @torch.no_grad()
    def transcribe_array(self, audio: np.ndarray) -> str:
        """Convenience — pass raw float32 16kHz array directly."""
        chunks = self.chunker.chunk(audio)
        for chunk in chunks:
            mel       = self._audio_to_mel(chunk)
            enc_out   = self.asr.encode(mel)
            token_ids = self.asr.decode(enc_out, max_new_tokens=self.max_new_tokens)
            text      = self.processor.decode(token_ids, skip_special_tokens=True)
            self.merger.add(text)
        return self.merger.flush()


# ── entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python transcribe.py <audio_file.wav>")
        sys.exit(1)

    asr    = StreamingASR()
    result = asr.transcribe_file(sys.argv[1])

    print("\n── transcript ──")
    print(result)
