"""Expressive delivery inside the real call pipeline: TaskManager's LLM loop and sync_history.

A fake LLM streams a tagged reply exactly the way bolna's LLM wrappers do: tokens of any size, cut
into chunks at the last space once 40 characters are buffered, with that space dropped. The tests check
what the voice was sent, what history keeps, and what survives a barge-in.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.delivery import DELIVERY_INSTRUCTIONS
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.llms.types import LatencyData, LLMStreamChunk

LOAN_REPLY = (
    "[pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure to sort it out today."
    "[neutral] Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait."
)
CLEAN_REPLY = (
    "I'm really sorry to hear that. There's no pressure to sort it out today. "
    "Your EMI of ₹1,24,500 for booking BK7Q92XZ can wait."
)
TAG_WORDS = ("[", "]", "pause", "empathetic", "neutral")


def wrapper_chunks(tokens, buffer_size=40):
    """What bolna's LLM wrappers yield (openai_base.py): cut at the last space, drop that space."""
    chunks, buffer = [], ""
    for token in tokens:
        buffer += token
        if len(buffer) >= buffer_size:
            split = buffer.rsplit(" ", 1)
            chunks.append(split[0])
            buffer = split[1] if len(split) > 1 else ""
    return chunks + [buffer]


def token_streams(text):
    """Tokens of every width from 1 to 14 characters, at every offset: many different chunk boundaries."""
    for width in range(1, 15):
        for offset in range(width):
            yield [text[:offset]] + [text[i : i + width] for i in range(offset, len(text), width)]


def pipeline(chunks, expressive=True, delays=None):
    """A TaskManager that runs only the streaming LLM loop, recording what goes to the voice.

    delays: seconds the fake LLM waits before each chunk (default none)."""
    seen = {"sent": []}
    start = time.monotonic()

    async def generate(messages, synthesize, meta_info):
        seen["messages"] = messages
        latency = LatencyData(sequence_id=4, first_token_latency_ms=100.0)
        for index, chunk in enumerate(chunks):
            if delays:
                await asyncio.sleep(delays[index])
            yield LLMStreamChunk(data=chunk, end_of_stream=index == len(chunks) - 1, latency=latency)

    async def handle_llm_output(next_step, text, should_bypass_synth, meta_info, **kwargs):
        seen["sent"].append((text, meta_info.get("delivery"), bool(meta_info.get("end_of_llm_stream"))))
        seen.setdefault("sent_at", []).append(time.monotonic() - start)

    tm = TaskManager.__new__(TaskManager)
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.stream = True
    tm.turn_based_conversation = False
    tm.expressive_delivery = expressive
    tm.language = "en"
    tm.llm_config = {"model": "gpt-4.1-mini"}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm.tools = {"input": MagicMock(reset_response_heard_by_user=MagicMock()), "llm_agent": MagicMock(generate=generate)}
    tm._stamp_llm_latency_dict = MagicMock()
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm.language_lock_reminder_due = lambda: False
    tm._handle_llm_output = handle_llm_output
    tm._TaskManager__process_stop_words = lambda data, meta_info: data
    tm._TaskManager__store_into_history = MagicMock()
    return tm, seen


async def run(chunks, expressive=True, delays=None):
    tm, seen = pipeline(chunks, expressive, delays)
    history_messages = [{"role": "system", "content": "You are a loan agent."}, {"role": "user", "content": "I lost my job."}]
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 6, "_non_fatal_errors": []}
    await TaskManager._TaskManager__do_llm_generation_impl(tm, history_messages, meta_info, "synthesizer")
    seen["history"] = tm._TaskManager__store_into_history.call_args.args[2].strip()
    seen["history_messages"] = history_messages
    seen["meta_info"] = meta_info
    return seen


def spoken(seen):
    """The pieces the voice actually receives (whitespace-only pieces are never synthesized)."""
    return [(text, delivery) for text, delivery, _ in seen["sent"] if text.strip()]


async def test_reply_split_across_chunks_reaches_voice_and_history_clean():
    for tokens in token_streams(LOAN_REPLY):
        seen = await run(wrapper_chunks(tokens))
        assert seen["history"] == CLEAN_REPLY, tokens

        pieces = spoken(seen)
        voice_text = "".join(text for text, _ in pieces)
        assert not any(word in voice_text for word in TAG_WORDS), tokens
        assert any("₹1,24,500" in text for text, _ in pieces), tokens
        assert any("BK7Q92XZ" in text for text, _ in pieces), tokens

        sorry_text, sorry = next((text, delivery) for text, delivery in pieces if "sorry" in text)
        assert sorry["style"] == "empathetic", tokens
        assert (sorry_text.index("I'm"), 400) in sorry["pauses"], tokens  # the pause comes before the words
        emi = next(delivery for text, delivery in pieces if "EMI" in text)
        assert emi["style"] is None, tokens

        ends = [end for _, _, end in seen["sent"]]
        assert ends[-1] and ends.count(True) == 1, tokens


async def test_a_stalled_llm_does_not_hold_the_first_words_past_their_pause():
    # The LLM sends the opening words, then stalls for 1 s: the words go out when their 400 ms pause runs out.
    chunks = ["[pause] [empathetic]I'm really sorry to", "hear that.", "Take your time."]
    seen = await run(chunks, delays=[0, 1.0, 0])
    first_text, first_delivery = spoken(seen)[0]
    assert first_text.strip() == "I'm really sorry to" and first_delivery["pauses"] == ()  # the wait used the pause
    assert 0.35 < seen["sent_at"][0] < 0.7, seen["sent_at"]
    assert seen["history"] == "I'm really sorry to hear that. Take your time."


async def test_a_barge_in_while_words_are_held_speaks_nothing_afterwards():
    chunks = ["[pause] [empathetic]I'm really sorry to", "hear that."]
    tm, seen = pipeline(chunks, delays=[0, 5.0])
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 6, "_non_fatal_errors": []}
    history = [{"role": "system", "content": "You are a loan agent."}, {"role": "user", "content": "I lost my job."}]
    turn = asyncio.create_task(TaskManager._TaskManager__do_llm_generation_impl(tm, history, meta_info, "synthesizer"))
    await asyncio.sleep(0.1)
    turn.cancel()  # the caller cuts in while the opening words wait for their sentence
    await asyncio.gather(turn, return_exceptions=True)
    await asyncio.sleep(0.6)  # past the pause: the release timer must be gone
    assert spoken(seen) == []


async def test_tone_note_does_not_leak_into_the_rest_of_the_turn():
    seen = await run(wrapper_chunks([LOAN_REPLY]))
    assert "delivery" not in seen["meta_info"]


async def test_instructions_go_to_the_llm_call_only_not_to_history():
    seen = await run(wrapper_chunks([LOAN_REPLY]))
    assert DELIVERY_INSTRUCTIONS in seen["messages"][0]["content"]
    assert seen["history_messages"][0]["content"] == "You are a loan agent."


async def test_with_the_flag_off_the_pipeline_behaves_as_before():
    reply = "Your EMI of ₹8,500 is due on the 15th. Would you like to pay by UPI?"
    chunks = wrapper_chunks([reply])
    seen = await run(chunks, expressive=False)
    assert [text for text, _, _ in seen["sent"]] == chunks
    assert all(delivery is None for _, delivery, _ in seen["sent"])
    assert DELIVERY_INSTRUCTIONS not in seen["messages"][0]["content"]


# --- Barge-in: history keeps only what the caller heard -------------------------------------------


class InputStub:
    last_heard_turn_id = 8
    last_heard_response_uid = "r8"
    response_heard_by_user = ""

    def get_response_heard_for_response(self, uid):
        return ""

    def get_response_heard_for_turn(self, turn_id):
        return ""

    def get_current_mark_started_time(self):
        return 0.0


def mark(text, duration, sent_ts):
    return {
        "type": "",
        "turn_id": 8,
        "response_uid": "r8",
        "sequence_id": 8,
        "duration": duration,
        "text_synthesized": text,
        "sent_ts": sent_ts,
    }


def interrupted_call(pieces, acked_count, playing_duration):
    """History holds the clean reply; the first pieces were heard (marks acked), the next is playing."""
    tm = TaskManager.__new__(TaskManager)
    tm.interruption_manager = InterruptionManager()
    history = ConversationHistory()
    history.append_user("I lost my job last month. I can't pay this week.")
    history.append_assistant(CLEAN_REPLY, turn_id=8, response_uid="r8")
    tm.conversation_history = history
    tm.tools = {"input": InputStub()}
    tm._turn_msg_map = {}
    tm._pending_assistant_history = {}
    tm._last_spoken_assistant = None
    tm.mark_event_meta_data = marks = MarkEventMetaData()

    now = time.time()
    for index, text in enumerate(pieces[:acked_count]):
        marks.update_data(f"m{index}", mark(text, 2.0, now - 30 + index))
        marks.record_heard_text(marks.fetch_data(f"m{index}"), text)
    marks.update_data("playing", mark(pieces[acked_count], playing_duration, now - 20))
    return tm, history, marks


def assistant_content(history):
    return next(m["content"] for m in reversed(history.messages) if m["role"] == "assistant")


async def test_barge_in_keeps_only_heard_clean_text_and_never_half_an_amount():
    seen = await run(wrapper_chunks([LOAN_REPLY]))
    pieces = [text for text, _ in spoken(seen)]
    amount_piece = next(i for i, text in enumerate(pieces) if "₹1,24,500" in text)

    for tenth in range(1, 10):  # the caller cuts in 10%, 20% ... 90% of the way through that piece
        tm, history, marks = interrupted_call(pieces, amount_piece, playing_duration=4.0)
        last_ack = marks.get_last_ack_ts_for_turn(8)
        await tm.sync_history(
            marks.mark_event_meta_data.items(),
            last_ack + 4.0,
            extend_with_playback_estimate=True,
            caller_onset=last_ack + 0.4 * tenth,
        )
        heard = assistant_content(history)
        assert CLEAN_REPLY.startswith(heard), (tenth, heard)
        assert not any(word in heard for word in TAG_WORDS), (tenth, heard)
        assert "₹" not in heard or "₹1,24,500" in heard, (tenth, heard)
        assert heard.startswith("I'm really sorry to hear that."), (tenth, heard)
