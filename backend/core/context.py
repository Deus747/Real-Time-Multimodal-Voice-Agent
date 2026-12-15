"""Conversation history, heard-text truncation, and live multimodal context tags.

Assistant chunks are recorded on the playback clock, so a barge-in can cut the transcript back
to exactly the text the user heard. History is trimmed in blocks rather than one turn at a time
so the llama-server prompt prefix stays cacheable across turns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from backend.core.events import FaceStateEvent, KeyframeEvent, SpeakerIDEvent
from backend.core.presence import PresenceTracker

INTERRUPTION_MARKER = "[interrupted by user]"
# A return is called "just now" in the face summary for this long; a gaze was "most of the
# answer" while the utterance is no older than this.
RETURNED_SUMMARY_S = 10.0
UTTERANCE_SUMMARY_S = 30.0
MIN_UTTERANCE_S = 1.5


def _format_seconds(seconds: float) -> str:
    """Whole seconds for the one-sentence presence summary (no decimals or raw metrics)."""
    return f"{max(1, int(round(seconds)))} s"


@dataclass(slots=True)
class AlignmentSegment:
    """Text spoken during one cumulative audio interval."""

    epoch: int
    text_segment: str
    start_ms: float
    end_ms: float


@dataclass(slots=True)
class ConversationTurn:
    """One user or assistant message in the conversation history."""

    role: str
    content: str
    epoch: int = 0
    metadata_tag: str = ""


class ChunkAlignmentLedger:
    """Maps cumulative synthesized audio intervals (start_ms, end_ms) to text segments."""

    def __init__(self) -> None:
        self._by_epoch: dict[int, list[AlignmentSegment]] = {}

    def record_chunk(
        self,
        epoch: int,
        text_segment: str,
        start_ms: float,
        end_ms: float,
    ) -> None:
        """Map one synthesized chunk's text to its cumulative playback interval."""
        if not text_segment and end_ms <= start_ms:
            return
        bucket = self._by_epoch.setdefault(epoch, [])
        bucket.append(
            AlignmentSegment(
                epoch=epoch,
                text_segment=text_segment,
                start_ms=float(start_ms),
                end_ms=float(max(start_ms, end_ms)),
            )
        )

    def text_up_to_ms(self, epoch: int, played_ms: float) -> str:
        """Return exact text heard by the user up to played_ms, discarding unheard tail."""
        if played_ms <= 0.0:
            return ""
        segments = self._by_epoch.get(epoch)
        if not segments:
            return ""

        parts: list[str] = []
        for seg in segments:
            if seg.end_ms <= played_ms:
                parts.append(seg.text_segment)
            elif seg.start_ms < played_ms < seg.end_ms:
                duration = seg.end_ms - seg.start_ms
                ratio = (played_ms - seg.start_ms) / duration if duration > 0 else 0.0
                parts.append(self._slice_segment_by_ratio(seg.text_segment, ratio))
                break
            else:
                break
        return "".join(parts).rstrip()

    @staticmethod
    def _slice_segment_by_ratio(text: str, ratio: float) -> str:
        ratio = max(0.0, min(1.0, ratio))
        if ratio <= 0.0 or not text:
            return ""
        if ratio >= 1.0:
            return text

        words = text.split()
        if len(words) <= 1:
            cutoff = max(1, int(round(len(text) * ratio)))
            return text[:cutoff]

        keep_count = int(len(words) * ratio)
        if keep_count <= 0:
            return ""
        leading_space = " " if text[0].isspace() else ""
        return leading_space + " ".join(words[:keep_count])

    def clear_epoch(self, epoch: int) -> None:
        """Drop every alignment segment of a cancelled epoch."""
        self._by_epoch.pop(epoch, None)


class ConversationContextManager:
    """Bounded multi-turn context manager with live multimodal tags and exact truncation."""

    def __init__(
        self,
        system_prompt: str = (
            "You are a fast, helpful, real-time multimodal voice assistant. "
            "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
        ),
        max_turns: int = 16,
        max_context_chars: int = 12000,
        presence: PresenceTracker | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.presence = presence
        self.max_turns = max(2, int(max_turns))
        self.max_context_chars = max(512, int(max_context_chars))
        self.ledger = ChunkAlignmentLedger()
        self._turns: deque[ConversationTurn] = deque()

        self._latest_face: FaceStateEvent | None = None
        self._latest_speaker: SpeakerIDEvent | None = None
        self._latest_keyframes: list[KeyframeEvent] = []

    @property
    def turns(self) -> list[ConversationTurn]:
        return list(self._turns)

    def update_face_state(self, face_event: FaceStateEvent) -> None:
        """Replace the latest frame's face state used by the live context."""
        self._latest_face = face_event

    def update_speaker_state(self, speaker_event: SpeakerIDEvent) -> None:
        """Replace the latest speaker-continuity event used by the live context."""
        self._latest_speaker = speaker_event

    def update_keyframes(self, keyframes: list[KeyframeEvent]) -> None:
        """Replace the keyframe ring mirrored into the live context tag."""
        self._latest_keyframes = list(keyframes)

    def build_live_metadata_tag(self) -> str:
        """Build compact live perception tag injected into inference context."""
        gaze = self._latest_face.gaze_direction if self._latest_face else "user_away"
        mouth = self._latest_face.mouth_state if self._latest_face else "mouth_closed"
        speaker = self._latest_speaker.status if self._latest_speaker else "enrolling"
        kf_count = len(self._latest_keyframes)
        extras: list[str] = []
        if self._latest_face:
            if self._latest_face.smiling:
                extras.append("smiling")
            if self._latest_face.brow_furrowed:
                extras.append("brow_furrowed")
            if self._latest_face.eyes_closed:
                extras.append("eyes_closed")
        extra_str = f", {', '.join(extras)}" if extras else ""
        return f"[User: {gaze}, {mouth}, {speaker}{extra_str} | VisualKeyframes: {kf_count}]"

    def add_user_turn(self, content: str, epoch: int = 0) -> ConversationTurn:
        tag = self.build_live_metadata_tag()
        turn = ConversationTurn(
            role="user",
            content=content.strip(),
            epoch=epoch,
            metadata_tag=tag,
        )
        self._turns.append(turn)
        self._enforce_bounds()
        return turn

    def record_assistant_chunk(
        self,
        epoch: int,
        text_delta: str,
        start_ms: float,
        end_ms: float,
    ) -> None:
        self.ledger.record_chunk(epoch, text_delta, start_ms, end_ms)
        turn = self._find_assistant_turn(epoch)
        if turn is None:
            if not text_delta:
                return
            turn = ConversationTurn(
                role="assistant",
                content=text_delta,
                epoch=epoch,
                metadata_tag=self.build_live_metadata_tag(),
            )
            self._turns.append(turn)
        else:
            turn.content += text_delta
        self._enforce_bounds()

    def set_user_turn_content(self, epoch: int, content: str) -> None:
        """Replace the LLM-facing content of the user turn of `epoch` (e.g. with the exact text
        the engine sent, live-context suffix included)."""
        for turn in reversed(self._turns):
            if turn.epoch == epoch and turn.role == "user":
                turn.content = content
                return

    def retract_exchange(self, epoch: int) -> str:
        """Remove the user turn and (unheard) assistant reply of `epoch`; return the user text.

        Used when the user keeps talking before any reply audio was heard: the committed
        utterance was only a pause, so the exchange never happened.
        """
        user_text = ""
        kept: deque[ConversationTurn] = deque()
        for turn in self._turns:
            if turn.epoch == epoch:
                if turn.role == "user":
                    user_text = turn.content
                continue
            kept.append(turn)
        self._turns = kept
        self.ledger.clear_epoch(epoch)
        return user_text

    def truncate_at_played_ms(self, epoch: int, played_ms: float) -> str:
        """Truncate assistant response strictly to heard audio and mark interruption."""
        heard = self.ledger.text_up_to_ms(epoch, played_ms)
        truncated = f"{heard} {INTERRUPTION_MARKER}".strip() if heard else INTERRUPTION_MARKER

        turn = self._find_assistant_turn(epoch)
        if turn is None:
            turn = ConversationTurn(
                role="assistant",
                content=truncated,
                epoch=epoch,
                interrupted=True,
                played_ms=float(played_ms),
            )
            self._turns.append(turn)
        else:
            turn.content = truncated

        self._enforce_bounds()
        return truncated

    def get_messages_for_llm(self, include_live_metadata: bool = True) -> list[dict[str, str]]:
        """Return bounded OpenAI-style messages.

        With include_live_metadata the system prompt carries the live perception tag and user
        turns carry the tag captured when they were spoken. Without it the messages are plain
        text that stays byte-identical across turns (prefix-cache friendly).
        """
        system_content = self.system_prompt
        if include_live_metadata:
            system_content = f"{system_content}\nLive Perception: {self.build_live_metadata_tag()}"

        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        for turn in self._turns:
            text = turn.content
            if include_live_metadata and turn.role == "user" and turn.metadata_tag:
                text = f"{turn.metadata_tag} {text}".strip()
            messages.append({"role": turn.role, "content": text})
        return messages

    def get_face_state_summary(self) -> str:
        """One short sentence about presence/attention for the live-context suffix.

        Durations matter to the model ("left 6 s ago" implies a different reply than "was
        briefly out of frame"), but yaw/pitch and raw tag names are omitted to save tokens
        and to keep the model from reciting sensor values.
        """
        if self.presence is None:
            return self._face_state_sentence_without_tracker()
        snap = self.presence.snapshot()
        if snap.present:
            if snap.multiple_faces:
                if not snap.looking_at_camera:
                    if snap.away_direction in ("looking_left", "looking_right"):
                        return (
                            "More than one person is visible on camera, and the candidate is "
                            "looking off to the side."
                        )
                    return (
                        "More than one person is visible on camera, and the candidate is "
                        "looking away."
                    )
                return "More than one person is visible on camera."
            if snap.last_event_kind == "returned" and snap.last_event_age_s <= RETURNED_SUMMARY_S:
                return (
                    "The candidate just came back into view after "
                    f"{_format_seconds(snap.last_event_duration_s)} away."
                )
            utterance = snap.utterance
            if (
                utterance is not None
                and utterance.duration_s >= MIN_UTTERANCE_S
                and snap.utterance_age_s <= UTTERANCE_SUMMARY_S
                and utterance.away_ratio >= self.presence.config.away_ratio_threshold
            ):
                return "The candidate looked away for most of their answer."
            if not snap.looking_at_camera:
                if snap.away_direction in ("looking_left", "looking_right"):
                    return "The candidate is in view but looking off to the side."
                return "The candidate is in view but looking away."
            return "The candidate is in view and looking at the camera."
        if not snap.ever_seen:
            return "The candidate has not appeared on camera yet."
        return f"The candidate left the camera view {_format_seconds(snap.absent_for_s)} ago."

    def _face_state_sentence_without_tracker(self) -> str:
        """Presence summary when debounced tracking is disabled (latest frame only)."""
        if self._latest_face is None:
            return "The candidate has not appeared on camera yet."
        if self._latest_face.face_count > 1:
            return "More than one person is visible on camera."
        if not self._latest_face.face_present:
            return "The candidate is not in view."
        if self._latest_face.gaze_direction == "looking_at_camera":
            return "The candidate is in view and looking at the camera."
        return "The candidate is in view but looking away."

    def get_speaker_state_summary(self) -> str:
        if self._latest_speaker is None:
            return "status=enrolling, score=0.00"
        s = self._latest_speaker
        return f"status={s.status}, score={s.score:.2f}, enrolled={s.speaker_enrolled}"

    def _find_assistant_turn(self, epoch: int) -> ConversationTurn | None:
        if epoch == 0 and self._turns and self._turns[-1].role == "assistant" and self._turns[-1].epoch == 0:
            return self._turns[-1]
        for turn in reversed(self._turns):
            if turn.role == "assistant" and turn.epoch == epoch:
                return turn
        return None

    def _enforce_bounds(self) -> None:
        """Trim the oldest turns in blocks, down to half the budget.

        Dropping one turn per new turn shifts the whole history every turn, so the LLM server's
        prompt-prefix cache misses after the system prompt and re-processes the full history.
        Block trimming keeps the prefix stable for max_turns/2 turns between trims.
        """
        if len(self._turns) <= self.max_turns and self._total_chars() <= self.max_context_chars:
            return
        keep_turns = max(2, self.max_turns // 2)
        while len(self._turns) > keep_turns:
            self._turns.popleft()
        while len(self._turns) > 1 and self._total_chars() > self.max_context_chars // 2:
            self._turns.popleft()
        # Chat templates expect history to open with a user turn after the system prompt
        while len(self._turns) > 1 and self._turns[0].role != "user":
            self._turns.popleft()

    def _total_chars(self) -> int:
        return sum(len(t.content) + len(t.metadata_tag) for t in self._turns)
