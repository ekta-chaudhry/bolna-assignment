# Work log: natural-sounding Bolna voice agents

Running log of decisions, findings, attempts and course changes. Source material for NOTES.md and the interview.

Deadline: Fri 11 Dec 2026, ~10 PM IST. Budget: ~6 hours.

## Decisions

| # | Date | Decision | Why | Alternatives considered |
|---|------|----------|-----|-------------------------|
| 1 | 10 Dec | Moments: **loan hardship** + **amounts/IDs** | Covers both kinds of moment (caller-started, agent-started) and both ways of deciding tone (LLM tags vs code rules). Both are hard to engineer, not just to word: tags must stay invisible across split chunks; amounts are spoken differently from how they're written, so an interruption mid-number breaks today's history trim. Fits Indian collections/payments calls. | Confused caller ("kya? phir se boliye" twice): more cross-turn state, but depends on LLM rephrasing (more paid calls, harder to test). Driving/brisk, Hinglish, good/bad news: less engineering depth. |
| 3 | 10 Dec | **LLM tags intent, code renders it.** Small fixed vocabulary (~4 tags); a code table maps each tag to provider settings (Azure SSML); guard rails: cap pauses, merge back-to-back pauses, reset mood per reply, drop unknown/cut-off tags; no tags → sounds like today. | Same pattern as Pipecat expressive conversation and ElevenLabs Agents. No extra model call, so no first-word delay; LLM understands context; tuning lives in tested code, not the prompt. | LLM writes raw SSML (untestable, provider-locked, malformed tag could be spoken); LLM returns JSON {tone, text} (can't stream); parallel classifier (extra paid call, races first word); keyword rules (miss most phrasings). |
| 4 | 10 Dec | **Tag filter lives in `_handle_llm_output`** (task_manager.py:4032). Emits clean text as packet data + a delivery note in meta_info; Azure synthesizer renders SSML from the note; other providers ignore it. The separately accumulated full reply (for history) gets the same cleaning. | Single choke point for every LLM provider; clean text means marks, history trim and transcript work unchanged. Azure synthesizes each ~40-char piece as its own request and stamps the mark with exactly that text. | Inside each LLM wrapper's chunker (OpenAI, Azure, Bedrock… duplicated); inside the Azure synthesizer only (tags would already have leaked into history/transcript). |
| 5 | 10 Dec | **Amounts/IDs: written form everywhere, spoken form only at render.** Filter never splits a number/ID across pieces (holds only the digit run; preceding text flows immediately). Our own code converts to Indian numbering (lakh/crore) and groups IDs, inside the Azure render step. Marks, history, transcript keep "₹1,24,500". | Existing history trim (`sync_history`, task_manager.py ~3360) already cuts back to whole words, and a number is one word, so history keeps the whole number or drops it, never "₹1,2". No mapping table needed. Own conversion is deterministic, testable, provider-independent; Azure's lakh handling unverified. | Convert in the filter (marks would carry "one lakh…", absent from LLM text → trim fails; needs spoken→written mapping); rely on Azure say-as (lakh support unverified). |
| 6 | 10 Dec | **Strip tone tags from the LLM's history** (words only). System prompt tells the model to stay gentle for the rest of a hardship conversation. | Plain reading of "history keeps only what they actually heard"; one cleaning step serves history, marks and transcript. | Keep tags in history like Pipecat (model stays consistent with its own tone, but history no longer equals what was heard). Trade-off to mention in NOTES.md. |
| 2 | 10 Dec | TTS provider: **Azure Speech, free F0 tier** | Free 500k chars/month; SSML gives pauses, prosody and styles; bolna's Azure synthesizer already builds SSML per text piece, so we extend the real path. | Sarvam (great Hinglish, pace/pitch/loudness, but no pause control); ElevenLabs/Cartesia/Deepgram (speed only through current code); OpenAI TTS instructions (paid). |

## Findings from mapping the codebase

- One turn: LLM stream → 40-char chunks cut at last space (`bolna/llms/openai_base.py:733`) → `_handle_llm_output` → `_synthesize` → `synthesizer.push()` → `__listen_synthesizer` → `__process_output_loop` → output handler (sends audio + mark events).
- Chunk cuts ignore sentences and numbers: `₹1,24,500` can be split across chunks.
- Voice speed is set once per call in each synthesizer's config. Nothing varies pace/pause/tone per utterance today.
- Interruption: marks say which text was played; `sync_history` → `update_transcript_for_interruption` (`task_manager.py:2955`) trims history by finding the heard text inside the LLM text with `str.find()`. Any markup or spoken-form rewrite (e.g. "one lakh…") breaks this match unless handled.
- Azure voice: `en-IN-NeerjaNeural` supports styles incl. **empathetic**, cheerful, newscast (per Microsoft's Indian voices announcement); `hi-IN-SwaraNeural` also has styles. Style set via `<mstts:express-as style=... styledegree=...>`. Exact list to confirm via the voice-list API once we have a key.
- Bolna reads `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` (`azure_synthesizer.py:46`).
- TTS libraries: most providers use raw `websockets`/`aiohttp`; Azure uses `azure-cognitiveservices-speech` 1.40.0 and already builds SSML (`azure_synthesizer.py:80`).

## Research: how others solve this (10 Dec)

Two camps:
1. **LLM writes expression tags, the TTS performs them.**
   - Pipecat "expressive conversation" (alpha): LLM writes universal tags (`<<sympathetic>>`, `[[laugh]]`, `^^emphasis^^`); per-provider adapters map them to markup (Azure, Cartesia, ElevenLabs, Gemini…); unsupported providers speak words only; transcripts carry only words; a tag cut off by an interruption is removed. Advice: keep the vocabulary ≤ ~15 or the LLM invents names. Note: Pipecat keeps tags in the LLM context. https://docs.pipecat.ai/pipecat/features/expressive-conversation
   - ElevenLabs Agents "expressive mode": LLM inserts `[laughs]`, `[whispers]`, `[sighs]`, guided by the system prompt. https://elevenlabs.io/docs/agents-platform/customization/voice/expressive-mode
2. **The TTS model infers delivery from context** (Hume Octave acting instructions, Cartesia Sonic-3.5, OpenAI TTS instructions). Less control, not on free tiers, not Azure.

Streaming lessons:
- Pipecat `PatternPairAggregator` holds text until a tag pair is complete across chunks; placed between LLM and TTS. LiveKit `tts_text_transforms` are streaming transforms that buffer across token boundaries. Same shape as our planned filter.
- Cartesia docs: buffer a tag's whole value when streaming; several break tags in quick succession can make the model hallucinate; emotion only works when consistent with the words; well-punctuated text already paces naturally, so use tags sparingly. https://docs.cartesia.ai/build-with-cartesia/sonic-3/ssml-tags

Numbers: no authoritative source on whether Azure en-IN reads `₹1,24,500` as lakh. One user report of an Azure Marathi currency bug. Test it on the first Azure call before deciding how much normalisation we own.

Takeaway: our "LLM tags intent, code renders per provider" design matches where the industry (Pipecat, ElevenLabs) has landed. Add: small fixed vocabulary, no back-to-back pauses, tone must agree with the words.

## Attempts and course changes

- **10 Dec: dropped the spoken→written mapping table for amounts.** Initial pitch: convert "₹1,24,500" to "one lakh…" early and map spoken words back to the written text when trimming history after an interruption. Reading `sync_history` showed the trim already snaps to whole words and works on the LLM's written text, so if marks keep the written form and conversion happens only at render, no mapping is needed. Simpler and fewer ways to fail.
- **10 Dec: corrected my own claim about chunk cuts.** I said `₹1,24,500` could be cut mid-number. Reading all wrappers (openai_base, azure_llm, litellm, gemini_llm): they cut with `rsplit(" ", 1)`, i.e. only at spaces, and drop that space (task_manager re-adds it via `llm_response += " " + data`). So a space-free token is never split today. Still design and test for arbitrary splits: the assignment requires it, tags/IDs with spaces do span pieces, and a mood must carry across pieces.
- **10 Dec: filter hook moves one level up.** Decision #4 named `_handle_llm_output`, but the full reply for history is accumulated in `__do_llm_generation_impl` (`llm_response += " " + data`, task_manager.py:5220) just before it calls `_handle_llm_output`. Filtering there cleans both the synth text and the history copy in one place.
- **10 Dec, step 1 (filter): `flush()` → `feed(chunk, final=True)`.** First version had a separate `flush()` at the end of a reply. The test "plain reply passes through unchanged" failed: a reply ending "…pay by UPI?" had "UPI?" held back (could be an ID start) and released by `flush()` as its own piece. In the pipeline each piece is a separate Azure request, so "UPI?" would be spoken on its own with odd intonation. Fix: the reply's last chunk and the end-of-reply release happen in one call, so held text joins the last piece. Caught by a test written before the code.
- **10 Dec, step 2 (Azure SSML + spoken forms).**
  - `build_ssml(text, voice, language, speed, delivery)` in `azure_synthesizer.py`; the synthesizer reads `meta_info["delivery"]`. No note → byte-identical to the old SSML (tested). With a note: `[pause]` → `<break>` (capped at 1 s), empathetic → `mstts:express-as style="empathetic"` + prosody rate −10 %, pitch −3 %, volume −10 % (starting values, to tune by ear). Amounts → Indian-numbering words at rate −10 %; IDs → `say-as characters` in groups of three with 300 ms breaks, rate −15 %.
  - Spoken forms are applied only when a delivery note exists (expressive mode on), so existing agents' audio does not change.
  - Bug caught by a test: `groups[-2] += groups.pop()` resolves the index before `pop()` runs, so it overwrote the first group. Split into two statements.
  - Checked: Azure synthesizer has `self.caching = False` hard-coded, so its text-keyed cache can't replay a piece with the wrong delivery. If caching is ever enabled, the key must include the delivery note.
  - Not yet verified live: whether `en-IN-NeerjaNeural` accepts `style="empathetic"`, and how the values sound.
- **10 Dec, step 3 (wiring into the call pipeline).**
  - Flag `ConversationConfig.expressive_delivery` (off by default, live calls only).
  - In `__do_llm_generation_impl`: one `DeliveryFilter` per reply. Each chunk is fed as `" " + data` (the same join history already used), history accumulates the clean pieces, and `_speak_delivery_pieces` sends each piece to `_handle_llm_output` with `meta_info["delivery"]`; `end_of_llm_stream` rides on the last piece only; the note is popped afterwards so a later goodbye/filler in the turn doesn't inherit the tone.
  - Tag instructions are added to the system prompt **for this LLM call only** (`with_delivery_instructions`, same pattern as the existing language-lock reminder). Why: only the path that filters tags is ever told about them. Other LLM paths (e.g. the language-switch speculative follow-up, which synthesizes its text directly) never see the instructions, and history stays clean, so they have no reason to write tags.
  - Text the LLM writes before a tool call is stored with `strip_tags`.
  - **Finding (interview):** task_manager joins chunks with a space (`" " + data`), so bolna assumes every chunk boundary is a word boundary; its wrappers guarantee that by cutting with `rsplit(" ")`. The filter itself handles splits anywhere (unit tests concatenate with ""), but a provider that split mid-word would already garble words today, independent of this change. The pipeline test therefore mirrors the real wrapper: tokens of every width 1–14 at every offset (105 layouts), re-chunked exactly like `openai_base.py`.
  - Tests fail without the task_manager change (3 of 5; the other 2 are regression guards: flag off = old behaviour, tone doesn't leak). 369 related existing tests and 1170 model/config tests still pass.
  - Barge-in through the real `sync_history`: caller cuts in 20 % / 50 % / 90 % through the amount piece → history "…Your" / "…Your EMI of" / "…₹1,24,500 for booking". Never half an amount, never a tag.
  - Observation: Azure synthesizes each ~40-char piece as its own request (e.g. "…BK7Q92XZ can" then " wait."). This is existing behaviour, but it may make intonation choppy across pieces. Possible later improvement: aggregate to sentence boundaries for HTTP-style synthesizers. Listen for it in the audio.
- **Known limitation found:** partial-playback estimate assumes every character takes equal time (`char_count = len(text) * proportion`). A number like "₹1,24,500" is 9 chars but ~3 s of speech, so the heard estimate is skewed around numbers. Note or fix if time allows.

## Open questions

- Keep tone tags in the LLM's own history (Pipecat does, so the model stays consistent) or strip them (simplest reading of "history keeps only what they heard")?
- Does Azure en-IN already read Indian amounts correctly? Decides how much number normalisation we write.

- Intentional pause before "I'm really sorry" vs the rule "first word no later than today": treat processing delay as forbidden, intentional silence as allowed? Possibly ask Bolna.
