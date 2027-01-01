# BitNet for Android

Chat app that runs Microsoft's BitNet b1.58 2B 4T on the NPU of a MediaTek phone. Made for and tested on a Xiaomi 17T Pro (MT6993, NPU 990, Android 17). It needs the Neuron Adapter 10 library that MediaTek ships in the system.

The model is downloaded once from Hugging Face (1.2 GB). Answers are computed on the phone. Only the optional web tools use the network.

## Parts

| Path | What it does |
|---|---|
| `app/src/main/cpp/bitnet_engine.cpp` | The engine: builds the NPU graphs, runs the model, samples. A separate program that talks JSON lines on stdin/stdout |
| `EngineClient.java` | Starts the engine as a child process, so a crash in the vendor library does not close the app |
| `AgentHarness.java` | Prompt template, context budget, tool calls |
| `Tools.java` | `web_search`, `web_fetch`, `run_code` (JavaScript) |
| `Tokenizer.java` | Llama 3 tokenizer, same output as Hugging Face `tokenizers` |
| `MainActivity.java`, `MessageView.java`, `Md.java`, `W.java` | The screens, on plain Android views |
| `Chat.java` | A conversation and its JSON file |

## How the engine works

- The ternary weights go to the NPU as native 2-bit tensors. The output layer is 4-bit; the best 96 candidates are scored again with the original weights.
- Writing: six layers, attention included, run in one NPU call, so a token takes 6 calls. Every call has a fixed cost of about 1 ms, which is why fewer calls matter.
- The KV cache (2048 positions) and all inputs and outputs are in memory shared with the NPU, bound once. The cache and the new token are scored separately inside the graph, so the cache is never copied.
- Reading the prompt: one graph per layer, 32 tokens at a time, attention on the CPU. The part of the prompt that is already in the KV cache is skipped.
- If the last tokens appeared before, the tokens that followed them are used as a guess and checked in one prompt pass. Each token is still sampled from the model's own output.
- Compiled graphs are kept in `npu_cache`. Change `NET_VERSION` (engine) and `CACHE` (`ModelStore.java`) when a graph changes.
- After loading, a short known text is scored. If the result is wrong, the cache is deleted and the app reports it.

Lessons about Neuron Adapter 10.1.4: a fully connected layer with 2560 outputs compiles to garbage, so it is padded to 3584. The residual stream exceeds the fp16 range, so it is carried at 1/16. Shared memory (AHardwareBuffer) is slower than plain pointers if it is bound again on every call, and much faster if it is bound once. With cache flush hint 3 the CPU caches have to be flushed by hand (`dc civac`).

## Build and test

```
gradle assembleDebug
gradle testDebugUnitTest          # also renders every screen to app/build/screens
BITNET_TOKENIZER=/path/tokenizer.json gradle testDebugUnitTest   # plus the agent loop
```

Accuracy and speed on the phone, with the engine copied to `/data/local/tmp`:

```
python tools/reference.py         # in a folder with the model: writes ref.json on a PC
./libbitnet_engine.so --model model.safetensors --cache DIR --score ref.json
./libbitnet_engine.so --model model.safetensors --cache DIR --bench 20
```
