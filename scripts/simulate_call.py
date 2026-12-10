"""A simulated web call through bolna's real TaskManager: before/after clips and an interrupted turn.

Only the caller's side is simulated:
- SimulatedClient stands in for the browser on bolna's default websocket. It plays the agent's audio
  in real time, sends each mark back once its audio has played (as the web client does), obeys
  "clear" on a barge-in, and records what the caller heard.
- ScriptedTranscriber stands in for speech-to-text. It emits the events Deepgram emits
  (speech_started, interim_transcript_received, transcript) while the caller "speaks" a line.

Everything else is the real pipeline: TaskManager, the OpenAI LLM wrapper, DeliveryFilter, the Azure
synthesizer, the default input/output handlers, barge-in handling and sync_history. The agent is set up
the way AssistantManager.run sets it up.

    python scripts/simulate_call.py loan --expressive off      # "before" clip
    python scripts/simulate_call.py loan --expressive on       # "after" clip
    python scripts/simulate_call.py interrupt --expressive on  # interrupted turn report
    python scripts/simulate_call.py loan --offline             # no API calls: fake LLM and fake Azure

Live runs read AZURE_SPEECH_KEY, AZURE_SPEECH_REGION and either OPENAI_API_KEY or OPENROUTER_API_KEY
(gpt-4o-mini through OpenRouter) from .env. Scenarios: loan, amount, interrupt, plus medical, fees and
card (untuned checks, demo/untuned/).

Writes demo/<scenario>_<before|after>.wav and a .json report: what the LLM wrote, what the voice was
sent, what history kept and what the transcript shows.
"""

import argparse
import asyncio
import base64
import json
import os
import re
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env", override=True)  # the repo's keys win over anything exported in the shell
# Every streaming agent builds an Azure OpenAI voicemail LLM; it is never called here (voicemail is off).
os.environ.setdefault("AZURE_OPENAI_BASE_URL", "https://unused.openai.azure.com")
os.environ.setdefault("AZURE_OPENAI_API_KEY", "unused")

import azure.cognitiveservices.speech as speechsdk  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import bolna.agent_manager.task_manager as task_manager_module  # noqa: E402
from bolna.models import Synthesizer  # noqa: E402
import bolna.synthesizer.azure_synthesizer as azure_module  # noqa: E402
from bolna.agent_manager.task_manager import TaskManager  # noqa: E402
from bolna.helpers.delivery import DELIVERY_INSTRUCTIONS  # noqa: E402
from bolna.helpers.utils import create_ws_data_packet  # noqa: E402
from bolna.llms.types import LatencyData, LLMStreamChunk  # noqa: E402
from bolna.transcriber.base_transcriber import BaseTranscriber  # noqa: E402

SAMPLE_RATE = 24000  # bolna's web-call rate; Azure is asked for the same
AGENT_VOICE = {"voice": "Neerja", "model": "Neural", "language": "en-IN"}
CALLER_VOICE = "en-IN-PrabhatNeural"

SYSTEM_PROMPT = """\
You are Priya, a polite collections agent for Sahaj Finance, on a phone call with Rohan Mehta about his \
personal loan. Facts: the monthly EMI is ₹8,500, due on the 15th. The total outstanding is ₹1,24,500. The \
loan reference is LN7Q92XZ. He can pay by a UPI link sent by SMS. If he is in difficulty you can request a \
one-time change of the EMI date by up to 15 days. A late payment costs a fee of ₹590. His customer ID is \
7720419385. The UPI link also accepts debit cards. Keep every reply under 40 words, as on a phone call."""

WELCOME = "Hello Rohan, this is Priya from Sahaj Finance, calling about your personal loan EMI."

# (caller line, seconds after the agent's reply starts playing at which the caller cuts in; None = waits)
SCENARIOS = {
    "loan": [("I lost my job last month. I can't pay this week.", None)],
    "amount": [("How much do I owe in total? And what's my loan reference number?", None)],
    "interrupt": [
        ("I lost my job last month. I can't pay this week.", None),
        ("Wait, can you move the date?", 2.5),
    ],
    # Not tuned on: checks that the fixes are not fitted to the three cases above.
    "medical": [("My father is in hospital and I've spent everything on his treatment.", None)],
    "fees": [("What's the late fee if I miss it? And what's my customer ID?", None)],
    "card": [("Can I pay with my debit card instead?", None)],
}

# Offline replies, shaped like what the model writes with and without the tag instructions.
OFFLINE_REPLIES = {
    "loan": (
        "I understand. Your EMI of ₹8,500 is due on the 15th. Would you like to pay by UPI?",
        "[pause] [empathetic]I'm really sorry to hear that. [pause] There's no pressure to sort it out "
        "today. I can check whether we can move your EMI date by up to 15 days.",
    ),
    "amount": (
        "Your total outstanding is ₹1,24,500 and your loan reference is LN7Q92XZ.",
        "Your total outstanding is ₹1,24,500 and your loan reference is LN7Q92XZ.",
    ),
    "medical": (
        "I'm sorry to hear about your father. Would you like me to request a later EMI date?",
        "[pause] [empathetic]I'm so sorry about your father. [pause] Would you like me to request a later EMI date?",
    ),
    "fees": (
        "The late fee is ₹590, and your customer ID is 7720419385.",
        "The late fee is ₹590, and your customer ID is 7720419385.",
    ),
    "card": ("Yes, the UPI link also accepts debit cards.", "Yes, the UPI link also accepts debit cards."),
    "followup": (
        "Sure, I can request a new date up to 15 days later.",
        "[empathetic]Of course. I can request a new date up to 15 days later. Would that help?",
    ),
}


def llm_config():
    """gpt-4o-mini on bolna's OpenAI code path; through OpenRouter when only an OpenRouter key is set."""
    if not os.getenv("OPENAI_API_KEY") and os.getenv("OPENROUTER_API_KEY"):
        # The OpenAI SDK reads these when bolna passes no key or endpoint: same client and streaming
        # wrapper, only the endpoint differs.
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
        os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
    model = "openai/gpt-4o-mini" if os.getenv("OPENAI_BASE_URL", "").startswith("https://openrouter.ai") else "gpt-4o-mini"
    return {"provider": "openai", "model": model, "max_tokens": 150, "temperature": 0.3}


def agent_config(expressive):
    return {
        "task_type": "conversation",
        "toolchain": {"execution": "parallel", "pipelines": [["transcriber", "llm", "synthesizer"]]},
        "tools_config": {
            "input": {"format": "pcm", "provider": "default"},
            "output": {"format": "pcm", "provider": "default"},
            "transcriber": {"provider": "scripted", "model": "scripted", "language": "en", "stream": True, "encoding": "linear16", "endpointing": 500},
            "llm_agent": {
                "agent_type": "simple_llm_agent",
                "agent_flow_type": "streaming",
                "llm_config": llm_config(),
            },
            # Through bolna's own model, so every default (buffer_size, caching ...) is what production gets.
            "synthesizer": Synthesizer(
                provider="azuretts", stream=True, audio_format="pcm", provider_config=AGENT_VOICE
            ).model_dump(),
        },
        "task_config": {
            "expressive_delivery": expressive,
            "hangup_after_silence": 60,
            "check_if_user_online": False,
            "call_terminate": 120,
        },
    }


class SimulatedClient:
    """The browser on bolna's default websocket: plays audio in real time, acks marks, obeys clear."""

    def __init__(self):
        self.inbox = asyncio.Queue()
        self.segments = []  # [start wall time, pcm, who]
        self.play_until = 0.0
        self.last_audio_at = 0.0
        self.pending_acks = []
        self.agent_audio = asyncio.Event()
        self.clears = []

    # --- what bolna calls -------------------------------------------------------------------------
    async def receive_json(self):
        message = await self.inbox.get()
        if message is None:
            raise WebSocketDisconnect(code=1000)
        return message

    async def send_text(self, text):
        self._on_message(json.loads(text))

    async def send_json(self, data):
        self._on_message(data)

    async def close(self, *args, **kwargs):
        pass

    # --- playback ---------------------------------------------------------------------------------
    def _on_message(self, message):
        now = time.time()
        if message["type"] == "audio":
            pcm = base64.b64decode(message["data"])
            if pcm[:4] == b"RIFF":
                pcm = pcm[44:]
            start = max(now, self.play_until)
            self.segments.append([start, pcm, "agent"])
            self.play_until = start + len(pcm) / (2 * SAMPLE_RATE)
            self.last_audio_at = now
            self.agent_audio.set()
        elif message["type"] == "mark":
            # A mark sent after a chunk is acked when that chunk has finished playing.
            delay = max(0.0, self.play_until - now)
            ack = {"type": "mark", "name": message["name"]}
            self.pending_acks.append(asyncio.get_running_loop().call_later(delay, self.inbox.put_nowait, ack))
        elif message["type"] == "clear":
            # Barge-in: stop playing now; unplayed audio is never heard and its marks never come back.
            self.clears.append(now)
            for handle in self.pending_acks:
                handle.cancel()
            self.pending_acks.clear()
            self._cut_agent_audio_at(now)
            self.play_until = now

    def _cut_agent_audio_at(self, cut):
        kept = []
        for start, pcm, who in self.segments:
            if who == "agent" and start >= cut:
                continue
            if who == "agent" and start + len(pcm) / (2 * SAMPLE_RATE) > cut:
                pcm = pcm[: int((cut - start) * SAMPLE_RATE) * 2]
            kept.append([start, pcm, who])
        self.segments = kept

    def add_caller_audio(self, pcm, start):
        self.segments.append([start, pcm, "caller"])

    async def wait_until_quiet(self, settle=2.0, timeout=45.0):
        """Until the agent has finished playing and sent nothing new for `settle` seconds."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            quiet_since = max(self.play_until, self.last_audio_at)
            if self.last_audio_at and time.time() - quiet_since > settle:
                return
            await asyncio.sleep(0.1)

    def write_wav(self, path, since):
        segments = [s for s in self.segments if s[0] + len(s[1]) / (2 * SAMPLE_RATE) > since]
        if not segments:
            return 0.0
        end = max(start + len(pcm) / (2 * SAMPLE_RATE) for start, pcm, _ in segments)
        total = int((end - since) * SAMPLE_RATE) + 1
        mix = [0] * total
        for start, pcm, _ in segments:
            offset = int((start - since) * SAMPLE_RATE)
            samples = memoryview(pcm).cast("h")
            for i, sample in enumerate(samples):
                j = offset + i
                if 0 <= j < total:
                    mix[j] = max(-32768, min(32767, mix[j] + sample))
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(_pack(mix))
        return total / SAMPLE_RATE


def _pack(samples):
    import array

    return array.array("h", samples).tobytes()


class ScriptedTranscriber(BaseTranscriber):
    """Stands in for Deepgram: emits its events while the simulated caller speaks a line."""

    instance = None

    def __init__(self, *args, input_queue=None, output_queue=None, **kwargs):
        super().__init__(input_queue)
        self.transcriber_output_queue = output_queue
        self.meta_info = {}
        self.current_turn_id = 0
        ScriptedTranscriber.instance = self

    async def run(self):
        self.connection_time = 0
        self.reset_billed_audio()
        self._drain_task = asyncio.create_task(self._drain_audio())

    async def _drain_audio(self):
        while True:  # nothing sends audio in a simulation; keep the queue empty anyway
            await self.input_queue.get()

    async def toggle_connection(self):
        self.connection_on = False

    async def cleanup(self):
        pass

    def get_meta_info(self):
        return self.meta_info

    async def say(self, text, seconds):
        """Speak `text` over `seconds`: speech_started, a growing interim per word, then the final transcript."""
        self.current_turn_id += 1
        meta = {"request_id": str(uuid.uuid4()), "origin": "transcriber", "user_start_ts_wall": time.time()}
        await self._emit("speech_started", meta)
        words = text.split()
        for count in range(1, len(words) + 1):
            await asyncio.sleep(seconds / len(words))
            await self._emit({"type": "interim_transcript_received", "content": " ".join(words[:count])}, meta)
        await asyncio.sleep(0.3)
        await self._emit({"type": "transcript", "content": text}, {**meta, "user_stop_ts_wall": time.time()})

    async def _emit(self, data, meta):
        self.meta_info = dict(meta)
        await self.transcriber_output_queue.put(create_ws_data_packet(data, dict(meta)))


# --- offline fakes (harness debugging only) ---------------------------------------------------------


class _Signal:
    def __init__(self):
        self.handlers = []

    def connect(self, handler):
        self.handlers.append(handler)

    def fire(self, event):
        for handler in self.handlers:
            handler(event)


class FakeSpeechSynthesizer:
    """Offline Azure: quiet audio as long as the text would take to say, delivered like the SDK does."""

    def __init__(self, speech_config=None, audio_config=None):
        self.synthesizing, self.synthesis_completed, self.synthesis_canceled = _Signal(), _Signal(), _Signal()

    @staticmethod
    def _pcm_for(markup):
        breaks = sum(int(ms) for ms in re.findall(r'<break time="(\d+)ms"/>', markup))
        words = re.sub(r"<[^>]+>", " ", markup)
        seconds = 0.065 * len(words.strip()) + breaks / 1000
        return bytes(int(seconds * SAMPLE_RATE) * 2)

    def _speak(self, markup):
        pcm = self._pcm_for(markup)

        def deliver():
            time.sleep(0.2)
            step = SAMPLE_RATE // 5 * 2
            for i in range(0, len(pcm), step):
                self.synthesizing.fire(SimpleNamespace(result=SimpleNamespace(audio_data=pcm[i : i + step])))
            self.synthesis_completed.fire(None)

        threading.Thread(target=deliver, daemon=True).start()
        done = SimpleNamespace(reason=speechsdk.ResultReason.SynthesizingAudioCompleted, audio_data=pcm)
        return SimpleNamespace(get=lambda: done)

    speak_ssml_async = _speak
    speak_text_async = _speak


def wrapper_chunks(text, buffer_size=40):
    """How bolna's LLM wrappers chunk a stream: cut at the last space once 40 characters are buffered."""
    chunks, buffer = [], ""
    for token in re.findall(r"\S+\s*", text):
        buffer += token
        if len(buffer) >= buffer_size:
            split = buffer.rsplit(" ", 1)
            chunks.append(split[0])
            buffer = split[1] if len(split) > 1 else ""
    return chunks + [buffer]


# --- the run ----------------------------------------------------------------------------------------


async def caller_audio(text, offline):
    """The caller's line as audio (a second Azure voice), so the clip has both sides of the call."""
    seconds = max(1.5, 0.33 * len(text.split()))
    if offline:
        return bytes(int(seconds * SAMPLE_RATE) * 2), seconds
    config = speechsdk.SpeechConfig(subscription=os.environ["AZURE_SPEECH_KEY"], region=os.environ["AZURE_SPEECH_REGION"])
    config.set_speech_synthesis_output_format(speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm)
    config.speech_synthesis_voice_name = CALLER_VOICE
    result = await asyncio.to_thread(lambda: speechsdk.SpeechSynthesizer(config, audio_config=None).speak_text_async(text).get())
    pcm = bytes(result.audio_data)
    return pcm, len(pcm) / (2 * SAMPLE_RATE)


def install_probes(tm, report, scenario, offline):
    """Record what the LLM wrote and what the voice was sent; offline, swap in the fakes."""
    llm = tm.tools["llm_agent"].llm
    real_stream = llm.generate_stream
    turn = {"n": 0}

    async def recorded_stream(messages, synthesize=True, meta_info=None, **kwargs):
        expressive = DELIVERY_INSTRUCTIONS in str(messages[0].get("content", ""))
        entry = {"turn": turn["n"], "llm_wrote": "", "chunks": []}
        turn["n"] += 1
        report["llm"].append(entry)
        if offline:
            key = ("loan" if scenario == "interrupt" else scenario) if entry["turn"] == 0 else "followup"
            reply = OFFLINE_REPLIES[key][1 if expressive else 0]
            stream = _offline_stream(reply)
        else:
            stream = real_stream(messages, synthesize=synthesize, meta_info=meta_info, **kwargs)
        async for chunk in stream:
            if isinstance(chunk, LLMStreamChunk) and isinstance(chunk.data, str):
                entry["chunks"].append(chunk.data)
                entry["llm_wrote"] += chunk.data if not entry["llm_wrote"] else " " + chunk.data
            yield chunk

    llm.generate_stream = recorded_stream

    real_build = azure_module.build_ssml

    def recorded_build(text, voice, language, speed=None, delivery=None):
        ssml = real_build(text, voice, language, speed, delivery)
        report["voice_sent"].append({"t": round(time.time(), 3), "text": text, "delivery": delivery, "ssml": ssml})
        return ssml

    azure_module.build_ssml = recorded_build
    if offline:
        azure_module.speechsdk.SpeechSynthesizer = FakeSpeechSynthesizer


async def _offline_stream(reply):
    latency = LatencyData(sequence_id=0, first_token_latency_ms=300.0)
    chunks = wrapper_chunks(reply)
    await asyncio.sleep(0.3)
    for index, chunk in enumerate(chunks):
        await asyncio.sleep(0.05)
        yield LLMStreamChunk(data=chunk, end_of_stream=index == len(chunks) - 1, latency=latency)


async def run(scenario, expressive, offline, outdir):
    task_manager_module.SUPPORTED_TRANSCRIBER_PROVIDERS["scripted"] = ScriptedTranscriber
    client = SimulatedClient()
    label = "after" if expressive else "before"
    report = {"scenario": scenario, "expressive_delivery": expressive, "offline": offline, "llm": [], "voice_sent": []}

    # As AssistantManager.run does it.
    tm = TaskManager(
        "Priya",
        0,
        agent_config(expressive),
        client,
        assistant_id="simulated-call",
        run_id=f"sim-{scenario}-{label}-{uuid.uuid4().hex[:6]}",
        agent_welcome_message=WELCOME,
        is_web_based_call=True,
        context_data={"recipient_data": {}},  # the browser call path: the welcome plays once the client sends "init"
    )
    await tm.load_prompt("Priya", 0, local=True, prompt_responses={"task_1": {"system_prompt": SYSTEM_PROMPT}})
    install_probes(tm, report, scenario, offline)

    call = asyncio.create_task(tm.run())
    client.inbox.put_nowait({"type": "init", "meta_data": {"context_data": {}}})
    await client.wait_until_quiet()  # the welcome message
    clip_start = time.time() - 0.3

    lines = SCENARIOS[scenario]
    for index, (line, cut_in_after) in enumerate(lines):
        if cut_in_after is not None:
            await asyncio.sleep(cut_in_after)  # the caller cuts in while the last reply is playing
        pcm, seconds = await caller_audio(line, offline)
        client.add_caller_audio(pcm, time.time())
        client.agent_audio.clear()
        await ScriptedTranscriber.instance.say(line, seconds)
        await asyncio.wait_for(client.agent_audio.wait(), 30)  # the reply starts playing
        next_cuts_in = index + 1 < len(lines) and lines[index + 1][1] is not None
        if not next_cuts_in:
            await client.wait_until_quiet()

    seconds = client.write_wav(outdir / f"{scenario}_{label}.wav", clip_start)
    # The history the LLM will read next turn; bolna clears it when the call ends, so read it now.
    report["history_kept"] = [
        {"role": m["role"], "content": m.get("content")} for m in tm.conversation_history.get_copy() if m["role"] != "system"
    ]
    client.inbox.put_nowait(None)  # the caller hangs up
    try:
        output = await asyncio.wait_for(call, 30)
    except asyncio.TimeoutError:
        output = {}
        call.cancel()

    report["barge_ins"] = len(client.clears)
    report["transcript"] = [
        {"role": m["role"], "content": m.get("content")}
        for m in (output or {}).get("messages", [])
        if m.get("role") != "system"
    ]
    (outdir / f"{scenario}_{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{scenario} {label}: {seconds:.1f}s of audio, {len(report['llm'])} LLM turns, {report['barge_ins']} barge-ins")
    print(f"  -> {outdir / f'{scenario}_{label}.wav'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=sorted(SCENARIOS))
    parser.add_argument("--expressive", choices=["on", "off"], default="on")
    parser.add_argument("--offline", action="store_true", help="fake LLM and fake Azure: no API calls")
    parser.add_argument("--out", default=str(REPO / "demo"))
    args = parser.parse_args()
    if args.offline:
        # The fake synthesizer never calls Azure, but bolna still builds a SpeechConfig from these.
        os.environ.setdefault("AZURE_SPEECH_KEY", "offline")
        os.environ.setdefault("AZURE_SPEECH_REGION", "centralindia")
        os.environ.setdefault("OPENAI_API_KEY", "offline")  # the client is built but generate_stream is faked
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args.scenario, args.expressive == "on", args.offline, outdir))


if __name__ == "__main__":
    main()
