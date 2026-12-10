"""A barge-in on a web call keeps only what the caller heard.

Runs the real web-call pieces end to end: DefaultOutputHandler sends the reply's audio and marks,
DefaultInputHandler applies the browser's mark acks, and TaskManager.sync_history trims history.
The output handler used to leave turn_id / response_uid off its marks (the telephony handler sets
them), so sync_history could not find the interrupted reply and kept all of it.
"""

import json
import time

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.input_handlers.default import DefaultInputHandler
from bolna.output_handlers.default import DefaultOutputHandler

PIECES = ["I'm really sorry to hear that. ", "There's no pressure to sort it out today. ", "Shall we move the date?"]
REPLY = "".join(PIECES).strip()
ONE_SECOND = b"\x01\x02" * 24000  # 16-bit PCM at 24 kHz


class FakeWebSocket:
    def __init__(self):
        self.text = []

    async def send_text(self, payload):
        self.text.append(payload)

    async def send_json(self, payload):
        pass


def audio_packet(text, last):
    return {
        "data": ONE_SECOND,
        "meta_info": {
            "type": "audio",
            "format": "pcm",
            "sequence_id": 3,
            "turn_id": 2,
            "response_uid": "r2",
            "response_group_uid": "r2",
            "message_category": "",
            "text_synthesized": text,
            "end_of_llm_stream": last,
            "end_of_synthesizer_stream": last,
        },
    }


async def call_interrupted_after(heard_pieces):
    marks = MarkEventMetaData()
    ws = FakeWebSocket()
    output = DefaultOutputHandler(websocket=ws, mark_event_meta_data=marks, is_web_based_call=True)
    browser = DefaultInputHandler(mark_event_meta_data=marks, observable_variables={})

    for index, text in enumerate(PIECES):
        await output.handle(audio_packet(text, last=index == len(PIECES) - 1))
    # Each piece sends a pre-mark and a post-mark; the browser acks both once that piece has played.
    mark_ids = [json.loads(payload)["name"] for payload in ws.text]
    for mark_id in mark_ids[: 2 * heard_pieces]:
        browser.process_mark_message({"name": mark_id})

    tm = TaskManager.__new__(TaskManager)
    tm.interruption_manager = InterruptionManager()
    tm.conversation_history = history = ConversationHistory()
    history.append_user("I lost my job last month. I can't pay this week.")
    history.append_assistant(REPLY, turn_id=2, response_uid="r2")
    tm.tools = {"input": browser}
    tm._turn_msg_map = {}
    tm._pending_assistant_history = {}
    tm._last_spoken_assistant = None
    tm.mark_event_meta_data = marks

    await tm.sync_history(marks.mark_event_meta_data.items(), time.time())
    return next(m["content"] for m in reversed(history.messages) if m["role"] == "assistant")


async def test_web_call_barge_in_trims_history_to_what_was_heard():
    assert await call_interrupted_after(1) == "I'm really sorry to hear that."
    assert await call_interrupted_after(2) == "I'm really sorry to hear that. There's no pressure to sort it out today."


async def test_web_call_marks_carry_the_reply_they_belong_to():
    marks = MarkEventMetaData()
    output = DefaultOutputHandler(websocket=FakeWebSocket(), mark_event_meta_data=marks, is_web_based_call=True)
    await output.handle(audio_packet(PIECES[0], last=False))
    audio_marks = [m for m in marks.mark_event_meta_data.values() if m["type"] != "pre_mark_message"]
    assert [(m["turn_id"], m["response_uid"], m["response_group_uid"]) for m in audio_marks] == [(2, "r2", "r2")]
