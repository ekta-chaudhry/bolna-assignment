# One interrupted turn

From `interrupt_after.json` / `interrupt_after.wav`: a full simulated web call through bolna's real
`TaskManager` (gpt-4o-mini, Azure `en-IN-NeerjaNeural`, `expressive_delivery` on). The caller cuts in
2.5 s after the reply starts playing, while the agent is between its two sentences.

**Caller:** "I lost my job last month. I can't pay this week."

**1. What the LLM wrote** (four streamed chunks, as bolna's OpenAI wrapper cut them)

```
[pause] [empathetic] I'm really sorry | to hear that, Rohan. [pause] Would you | like to discuss a possible change in | your EMI date?
```

**2. What the voice was sent** (two Azure requests; no tag is ever in the text)

| Text | Delivery note | Rendered as |
|---|---|---|
| `I'm really sorry to hear that, Rohan.` | empathetic, 100 ms pause before | The opening words waited 300 ms for their sentence end, so the 400 ms pause became 100 ms: the first word is heard at the same moment, and the sentence is one request. |
| `Would you like to discuss a possible change in your EMI date?` | empathetic, 400 ms pause before | Yes/no question: rise at the end instead of the empathetic pitch drop. |

SSML of the first request:

```xml
<voice name="en-IN-NeerjaNeural"><mstts:silence type="Leading-exact" value="0ms"/><mstts:silence type="Tailing-exact" value="200ms"/>
<mstts:express-as style="empathetic"><prosody rate="-10%" volume="-10%" pitch="-3%"> <break time="100ms"/>I'm really sorry to hear that, Rohan. </prosody></mstts:express-as></voice>
```

**3. Caller cuts in:** "Wait, can you move the date?" Bolna sends `clear`, the client stops playback, and
the marks for unplayed audio never come back.

**4. What history kept** (what the LLM reads on the next turn)

```
assistant: I'm really sorry to hear that, Rohan.
user:      Wait, can you move the date?
assistant: Yes, I can help with a one-time change of your EMI date by up to 15 days. Would you like to proceed with that?
```

The unheard question is gone, and no tag or pause is in it.

**5. What the transcript shows:** the same three lines.

Without the fix in `bolna/output_handlers/default.py`, history on a web call kept the whole reply
("…Would you like to discuss a possible change in your EMI date?"), because web-call marks carried no
`turn_id` and `sync_history` skipped the trim. See NOTES.md.
