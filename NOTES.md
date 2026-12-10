# Natural-sounding Bolna voice agents — notes

**Run the tests** (after `pip install -e '.[dev]'`): `python -m pytest tests/test_expressive_*.py tests/test_web_call_barge_in_history.py` (67 tests, ~3 s).
**Hear it:** `demo/` has before/after audio for both moments and the interrupted turn, each with a JSON of what the
LLM wrote, what the voice was sent, what history kept and the transcript; `demo/INTERRUPTED_TURN.md` walks
through one barge-in. Recorded by `scripts/simulate_call.py`: a web call through bolna's real `TaskManager`
(scripted caller, gpt-4o-mini, Azure `en-IN-NeerjaNeural`).

## The two moments

1. **Hardship** ("I lost my job, I can't pay this week"). The caller starts it, so only the LLM can spot it:
   the model chooses the tone, code applies it.
2. **Amounts and IDs** ("₹1,24,500", "LN7Q92XZ"). The agent starts it, so code decides alone: Indian
   numbering in words, IDs spelled in groups of three, a little slower.

## How it works (flag `expressive_delivery`, off by default; off = byte-identical)

- **LLM tags intent, code renders it.** The prompt allows only `[pause]`, `[empathetic]`, `[neutral]`. A filter
  in the LLM loop strips them as the reply streams, whatever the chunk split, and hands the voice clean text
  plus a delivery note. History, marks and transcripts only see clean text; spoken forms of amounts exist only
  in the SSML.
- **Pacing.** Azure pads every request with ~1 s of silence, so each piece boundary was dead air. Pieces are
  now whole sentences, `[pause]` is a `<break>` inside the sentence, and padding is set explicitly.
- **First word no later than today.** The first piece still goes out with the first LLM chunk. When a reply
  opens with `[pause]`, its words may wait for the sentence end, and the pause shrinks by the time waited;
  a timer releases them if the LLM stalls. Tag instructions add no meaningful first-token delay (median
  1.19 s vs 1.33 s, n=5 each, overlapping ranges).
- **Questions.** Yes/no questions in the empathetic tone rise at the end instead of falling.
- **Barge-in.** Web-call marks in bolna carried no `turn_id`, so `sync_history` kept the whole reply. Fixed
  in `output_handlers/default.py`; history now keeps only what was heard.

## What I changed course on

- First recordings had *more* pauses than before. Measuring each gap led to Azure's padding.
- "Hold for 40 clean characters" would have delayed bolna's first chunk; replaced by the pause-pays rule.
- A stream wrapper for the stall timer would have broken the client's timeouts; a side timer replaced it.

## Not solved

- A reply **without** an opening pause is still split at the first chunk (~0.3 s gap, broken intonation).
  Fixing it means delaying the first word.
- Tuned on one voice; rendered for Azure only; yes/no detection is English-only.
- Bolna estimates heard text by character count, which is coarser around long amounts.
- Checked on three untuned cases (`demo/untuned/`), on a simulated web call, not a phone line.
- The padding fix would help every Azure agent, but changes default audio, so it stays behind the flag.

## How I used AI, and how I checked it

I worked with Claude Code as a pair. It mapped the codebase, researched how others solve expressive TTS
(Pipecat, ElevenLabs, Cartesia, LiveKit), wrote the code, tests and the simulated call, and ran the
measurements. I made the decisions (moments, Azure, tags-intent/code-renders, stripping tags from history,
fixing bolna's web marks, the pacing and question fixes), listened to every clip, and caught three issues
the numbers hadn't: extra pauses in the first "after", a seam after "sorry", and a question that sounded
like a statement. The key tests were each run against the code without their change to see them fail;
live LLM and TTS calls were estimated and approved before running. A running log of every decision and
course change is in `WORKLOG.md`.
