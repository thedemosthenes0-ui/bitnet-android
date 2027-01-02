# Changelog

## 1.1, in work (not released, not yet run on the phone)

- Draft model: the small size (d1024, 1 layer) is chosen: 2.33 tokens per pass on the full exam after 2 h, the large one (d1280, 2 layers) 2.28 at about twice the CPU work. The conversation writer takes its mix of use cases from `job.json` (`cats`).
- A small draft model on the CPU guesses the next tokens and the NPU checks up to 8 at once. Every token is still sampled from BitNet itself.
- Short chats (up to 1024 tokens) run on nets with half the window. Packed weights: 20 % faster with the same output.
- "Quiz me" asks a question and waits for your answer, instead of starting the calculator or looking up the answer itself.
- `tools/draft`: writes the training text, trains and scores the draft model per use case.

## 1.0 (36), 2027-01-01

Measured on a Xiaomi 17T Pro, hot and busy: 45 to 55 ms per token at any context length in the benchmark (was 88 to 124), about 14 tok/s in a live chat at low battery. 188 of 188 tokens match the CPU reference. First start after the update compiles for about 3 minutes, later starts take about 10 s.

Engine
- New graphs: six whole layers per NPU call, attention included. A token takes 6 calls instead of 121.
- The KV cache and all inputs and outputs live in memory shared with the NPU and are bound once, so nothing is copied.
- The prompt is read 32 tokens at a time, and only the part that changed since the last request.
- Text that repeats something earlier in the chat (code, quotes, tool results) is checked several tokens at a time. The result is the same as writing it token by token.
- Checked against a CPU reference (`tools/reference.py`), plus a self test at every start.
- Compiling uses as many processes as fit in free memory. Broken or old compiled files are removed.

App
- New screens: chat with markdown, code blocks and tables; chat history; settings; sources; model download.
- The web tools are used when the message clearly asks for them (a link, "search", "latest", "weather"), and the model gets example turns instead of a description. "hello" no longer starts a search.
- You can write while the NPU is being prepared. The message is queued.
- Stop, answer again, edit and resend, copy, share text into the app.
- If the engine stops, it is started again by itself.
- Text from users and web pages can no longer contain control tokens that end or fake a turn.
- New name (BitNet) and launcher icon. The old NPU probe is gone.
