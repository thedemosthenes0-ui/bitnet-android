# Changelog

## 1.0 (36), 2027-01-01

Engine
- New graphs: six whole layers per NPU call, attention included. A token takes 6 calls instead of 121.
- The KV cache and all inputs and outputs live in memory shared with the NPU and are bound once, so nothing is copied.
- The prompt is read 32 tokens at a time, and only the part that changed since the last request.
- Text that repeats something earlier in the chat (code, quotes, tool results) is checked several tokens at a time. The result is the same as writing it token by token.
- Checked against a CPU reference (`tools/reference.py`), plus a self test at every start.
- Compiling uses as many processes as fit in free memory. Broken or old compiled files are removed.

App
- New screens: chat with markdown, code blocks and tables; chat history; settings; sources; model download.
- You can write while the NPU is being prepared. The message is queued.
- Stop, answer again, edit and resend, copy, share text into the app.
- If the engine stops, it is started again by itself.
- Text from users and web pages can no longer contain control tokens that end or fake a turn.
- New name (BitNet) and launcher icon. The old NPU probe is gone.
