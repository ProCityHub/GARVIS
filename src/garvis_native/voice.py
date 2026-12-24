"""GARVIS native voice interfaces — ProCityHub / Adrien D. Thomas.

Ring 5: vendor-neutral speech-to-text / text-to-speech pipeline
interfaces, deterministic in-memory fakes for offline tests, and
honest stubs where real hardware or a real speech engine would go.

Nothing here opens a microphone, plays audio, or calls a speech
service. The fakes are labelled fakes: their "audio" is UTF-8 bytes,
not sound. This module is new GARVIS-native code.
"""
from __future__ import annotations

import struct
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Callable, Protocol, runtime_checkable


@dataclass(frozen=True)
class AudioChunk:
    """A block of audio samples plus the format needed to read them.

    ``encoding`` is ``"pcm16"`` for real sample data (signed 16-bit
    little-endian, interleaved by channel) or ``"fake-utf8"`` for the
    in-memory fakes, whose bytes are text, not sound.
    """

    data: bytes
    sample_rate: int = 16000
    channels: int = 1
    encoding: str = "pcm16"

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray)):
            raise ValueError("audio data must be bytes")
        object.__setattr__(self, "data", bytes(self.data))
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.channels <= 0:
            raise ValueError("channels must be positive")
        if self.encoding not in ("pcm16", "fake-utf8"):
            raise ValueError(f"unknown encoding {self.encoding!r}")
        if self.encoding == "pcm16" and len(self.data) % (2 * self.channels):
            raise ValueError("pcm16 data must contain whole frames")

    @property
    def frame_count(self) -> int:
        if self.encoding != "pcm16":
            return 0
        return len(self.data) // (2 * self.channels)

    @property
    def duration_seconds(self) -> float:
        """Real duration for pcm16; 0.0 for fake audio (it has none)."""
        if self.encoding != "pcm16":
            return 0.0
        return self.frame_count / self.sample_rate

    def peak_amplitude(self) -> float:
        """Largest absolute pcm16 sample, normalized to [0, 1]."""
        if self.encoding != "pcm16" or not self.data:
            return 0.0
        samples = struct.unpack(f"<{len(self.data) // 2}h", self.data)
        return float(max(abs(s) for s in samples) / 32768.0)

    def is_silence(self, threshold: float = 0.01) -> bool:
        """Simple energy gate. Fake audio is never 'silence' unless empty."""
        if not self.data:
            return True
        if self.encoding != "pcm16":
            return False
        return self.peak_amplitude() <= threshold


@dataclass(frozen=True)
class Transcript:
    """Speech-to-text result. ``is_final=False`` marks a partial."""

    text: str
    is_final: bool = True
    confidence: float | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class SynthesisResult:
    """Text-to-speech result: the audio plus the text it speaks."""

    audio: AudioChunk
    text: str
    voice: str | None = None


@runtime_checkable
class SpeechToText(Protocol):
    """Contract for any speech recognizer body, local or hosted."""

    name: str

    def transcribe(self, audio: AudioChunk) -> Transcript: ...


@runtime_checkable
class TextToSpeech(Protocol):
    """Contract for any speech synthesizer body, local or hosted."""

    name: str

    def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult: ...


class InMemorySpeechToText:
    """Deterministic fake recognizer for offline tests.

    Serves queued transcripts in order; when the queue is empty it
    decodes ``fake-utf8`` audio back to its text (so a fake-TTS ->
    fake-STT round trip works), and returns an empty final transcript
    for real pcm16 it cannot actually hear. It never pretends to have
    recognized speech it did not.
    """

    name = "garvis-fake-stt"

    def __init__(self, transcripts: Iterable[str | Transcript] = ()) -> None:
        self._queue: deque[Transcript] = deque(
            t if isinstance(t, Transcript) else Transcript(text=t) for t in transcripts
        )
        self.heard: list[AudioChunk] = []

    def queue(self, transcript: str | Transcript) -> None:
        self._queue.append(
            transcript if isinstance(transcript, Transcript) else Transcript(text=transcript)
        )

    def transcribe(self, audio: AudioChunk) -> Transcript:
        self.heard.append(audio)
        if self._queue:
            return self._queue.popleft()
        if audio.encoding == "fake-utf8":
            return Transcript(text=audio.data.decode("utf-8"), confidence=1.0)
        return Transcript(text="", confidence=0.0)


class InMemoryTextToSpeech:
    """Deterministic fake synthesizer: "audio" is the UTF-8 text itself.

    Clearly labelled ``fake-utf8`` so no downstream code can mistake
    it for playable sound.
    """

    name = "garvis-fake-tts"

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.spoken: list[str] = []

    def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult:
        if not text.strip():
            raise ValueError("cannot synthesize empty text")
        self.spoken.append(text)
        return SynthesisResult(
            audio=AudioChunk(
                data=text.encode("utf-8"),
                sample_rate=self.sample_rate,
                encoding="fake-utf8",
            ),
            text=text,
            voice=voice,
        )


@dataclass(frozen=True)
class VoiceTurn:
    """One full voice exchange: what was heard, answered, and spoken."""

    transcript: Transcript
    reply_text: str | None
    reply_audio: SynthesisResult | None


@dataclass
class VoicePipeline:
    """STT -> responder -> TTS, with each body swappable.

    The responder is any callable from heard text to reply text (or
    None for no spoken reply) — in the full system that is where the
    heartbeat-governed kernel sits. Silent input short-circuits: the
    responder is not called and nothing is spoken.
    """

    stt: SpeechToText
    tts: TextToSpeech
    responder: Callable[[str], str | None] | None = None
    voice: str | None = None
    turns: list[VoiceTurn] = field(default_factory=list)

    def process_audio(self, audio: AudioChunk) -> VoiceTurn:
        if audio.is_silence():
            turn = VoiceTurn(transcript=Transcript(text=""), reply_text=None, reply_audio=None)
            self.turns.append(turn)
            return turn
        transcript = self.stt.transcribe(audio)
        reply_text: str | None = None
        reply_audio: SynthesisResult | None = None
        if self.responder is not None and transcript.text.strip():
            reply_text = self.responder(transcript.text)
            if reply_text:
                reply_audio = self.tts.synthesize(reply_text, voice=self.voice)
        turn = VoiceTurn(transcript=transcript, reply_text=reply_text, reply_audio=reply_audio)
        self.turns.append(turn)
        return turn

    def speak(self, text: str) -> SynthesisResult:
        return self.tts.synthesize(text, voice=self.voice)


class HardwareSpeechToText:
    """Honest stub: no microphone driver or speech engine is bundled."""

    name = "garvis-hardware-stt-stub"

    def transcribe(self, audio: AudioChunk) -> Transcript:
        raise NotImplementedError(
            "no speech-recognition engine is bundled yet; "
            "supply a SpeechToText body or use InMemorySpeechToText offline"
        )


class HardwareTextToSpeech:
    """Honest stub: no speech synthesizer or speaker output is bundled."""

    name = "garvis-hardware-tts-stub"

    def synthesize(self, text: str, *, voice: str | None = None) -> SynthesisResult:
        raise NotImplementedError(
            "no speech-synthesis engine is bundled yet; "
            "supply a TextToSpeech body or use InMemoryTextToSpeech offline"
        )


class MicrophoneInput:
    """Honest stub: capturing live audio needs a device driver."""

    def record(self, seconds: float) -> AudioChunk:
        raise NotImplementedError(
            "microphone capture is not bundled; feed AudioChunk data "
            "from your own capture layer into VoicePipeline.process_audio"
        )


class SpeakerOutput:
    """Honest stub: playing audio needs a device driver."""

    def play(self, audio: AudioChunk) -> None:
        raise NotImplementedError(
            "speaker playback is not bundled; hand SynthesisResult.audio "
            "to your own playback layer"
        )
