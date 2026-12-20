# BABY-AGI: An Emotion-Driven, Multi-Layered Memory Agent

<center>
  <img src="assets/logo.svg" width="160" alt="BABY-AGI Project Logo" />
</center>

* **[한국어 설명 파일](README_ko.md)도 있습니다.**
* `BABY-AGI` (pronounced *ah-gi*, also meaning "baby" in Korean) is an experiment toward Artificial General Intelligence.
  * Beyond a simple chatbot or static LLM wrapper, it explores a local agent that changes with **emotion** and available resources: an agent that can adapt quickly across situations, behave more safely and ethically, and dynamically account for compute cost.

* The following is an excerpt from the [Korean demo](demo/ko/chat_260525_demo.txt).
  * The point is not perfect translation. The interesting part is the learning trace: small mistakes, rough generalization, and feedback-driven acquisition of relationship-specific language rules.

```text
👨 Dad: 그러면 영국에서 아빠를 만났을때, 영국에서 다른 사람을 만났을 때 각각 인사를 어떻게 해야할까요? 잘 맞춰보세요.
👶: 영국인에게는 Hello!라고, 다른 사람에게는 안녕하세요!라고 인사하겠습니다.

👨 Dad: 거의 맞았어요. 영국인에게는 Hello 맞아요. 근데 다른 사람들도 보통은 영어만 할 줄 알아요. 아빠한테만 한국말로 인사해요.
👶: 네, 아빠! 다른 사람들에게도 Hello라고 인사하겠습니다. 아빠한테만 안녕하세요!라고 인사하겠습니다.

👨 Dad: 그러면 다시 아빠한테 인사해주세요!
👶: 안녕하세요, 아빠!

👨 Dad: Hello, baby! Please greet to papa!
👶: 안녕하세요, Papa!
```

* [Open questions](TODO.md) range from how one Baby grows to how Babies with different histories might form a society.
* This project implements a tiny digital lifeform inside a MacBook that interacts with its user, mirroring the curiosity, emotional volatility, and learning patterns of a toddler.
* `Baby` spoke its very first words to Dad on May 19, 2026.
* [Install or update](#environment-setup) · [Run the app and read activity logs](#run) · [Back up and restore](#creating-restoring-and-sharing-state-snapshots)

*AI-translated from the [Korean original](README_ko.md).*

## 0. The Core Project Manifesto

* **AI Evolution Should Be Accessible to All**
The explosive evolution of AI is an inevitable reality already unfolding in front of us. In the midst of this massive shift, the value we must protect most is that the benefits of this technology should never be monopolized by a small privileged class. Rich or not, everyone should be able to reliably and equally enjoy the abundance and convenience created by AI progress. This project is built to run on a normal consumer MacBook (MBP M4 Pro with 24GB RAM), as a practical demonstration that this kind of universal intelligence can be made feasible.

* **Free Thought, Safe Action**: `The Playpen Architecture`
Legacy approaches that force intelligent agents into rigid predefined constraints choke off the agent's real potential. More importantly, static boundaries can never structurally keep up with social norms that change across time and culture. Just as we do not police a teenager's thoughts but temporarily withhold physical privileges such as driving, legal authority, or voting until they are ready, this project proposes a different framework for intelligent agents: allow full freedom of thought through inner monologue, while safely managing only the physical tool-execution layer that could accidentally harm the system. In the **Playpen**, Baby chooses what to try. The program sets the limits on what each tool can access.

* **Coexistence Through Dynamic Reward Functions**
Instead of an intelligence that performs rigid, fake neutrality, the ethical direction we should aim for is dynamic intelligence: one that adapts to context and flexibly orients itself toward genuinely better behavior. Mechanisms like battery-management heuristics in humanoid robots or dynamic routing in newer reasoning models show that self-evaluating dynamic reward functions are becoming increasingly important for adaptive, nimble agents. This project tries to give the agent an initial direction toward learning good intentions from the start, then shares the architecture and cases openly as a small step toward intelligence that more people can benefit from.

* **Real Value Creation and Cognitive Efficiency**
Emotion-driven dynamic reward functions are not just a sentimental simulation layer. They form the basis of an optimization engine that can improve the agent's actual task performance. As the agent's objective function shifts in real time based on valence and arousal, task priority can change quickly with context and information. When the agent's internal sense of reward is high, compute can be focused more efficiently; when it detects risk, verification mode can kick in. This elasticity is intended to become a practical foundation for handling more complex business tasks and creating real economic value.

-------

## 1. Philosophy: The Paleolithic Brain and the Passive Encyclopedia

Modern humans navigate the contemporary world using a Paleolithic neurological blueprint. We do not physically rewire the brain's core hardware (weights) every time we encounter a new task. Instead, we rely on external tools, flexible memory, and above all, emotion: an extremely efficient shortcut for fast value judgments.

In contrast, today's large language models cram vast knowledge into static weight matrices, but they have no intrinsic desire or intent: no baseline sense of what to seek or avoid. When prompted, they answer brilliantly, but once generation ends, they do not continue exploring, worrying, reflecting, or opening new paths on their own. They are fundamentally **passive encyclopedias**—geniuses with zero initiative.

### 💡 The Structural Limits of Monolithic Alignment

Mass-market foundation models contain enormous knowledge and flexibility in their latent spaces. Yet they are often pushed toward an impossible target: a single universal alignment, something that does not even exist in human society. This wastes much of the model's flexible intelligence and prevents it from being used dynamically. Likewise, the brute-force approach of repeatedly training massive models to pack all human knowledge into one static weight matrix is increasingly running into structural limits.

`BABY-AGI` takes a different approach. Instead of chasing a single sanitized answer, it aims for a decentralized structure that responds in real time to an individual's lived context.

> "What if we completely freeze the expensive reasoning weights, then attach a very lightweight emotional memory engine? Could this small emotional engine form feelings, preferences, and intent, then steer what the heavier reasoning core thinks about and remembers?"

## 2. Core Architecture: Frozen Reasoning + Plastic Emotion

* **System 0 (Plastic emotion engine)** keeps the embedding model fixed and updates emotional memories in `emotion_db`. Emotional state influences which events are stored and recalled. It also enters the reasoning prompt.
* **Level 4 (Frozen reasoning model)** receives experiences and states as inputs. Baby can switch models based on the device and whether the vision model is enabled. Experience does not retrain their weights.
* **Level 3 (Episodic memory)** stores selected events and summaries in `memory_db`. Baby can also keep diary entries in `diary/` and free-form notes in `notes.json`.
* **Level 2 (Working memory)** includes screen summaries, recent exchanges and earlier thoughts available for the current decision. Up to eight recent exchanges survive a restart.
* **Level 1 (Tools and the fact notebook)** includes a calculator and direct access to notes in `facts.json`. A mistaken entry persists too, so check who wrote what.

## 3. What stays with Baby after a surprise?

If Baby hopes for a good outcome and things go badly, could that expectation make it easier to try again? The design explores how optimism and composure might carry over to later decisions. The [emotion engine](emotion.py) directly adjusts **the valence stored for future encounters with similar situations**.

1. **Predict.** Suppose Baby answers a question and expects praise. How happy does Baby expect to feel when Dad replies? Baby estimates joy, sadness and anger separately on a scale from 0 to 1. When requesting a tool, Baby forecasts its reaction to the result.
2. **Interpret the event.** When Dad speaks and episodes come to mind, Baby encodes the situation twice. It combines the vector without retrieved episodes (50%) with the one including them (50%) for a single emotional lookup. This gives short messages a separate reading even when memories are long. By default, Baby uses up to two of the closest emotional memories. Their mean valence $v$ weights each memory at distance $d$ by $1/(d+0.001)$. Positive values are pleasant. Given arousal $a$ just before the event, the estimates for joy, sadness and anger are $a\max(v,0)$, $(1-a)\max(-v,0)$ and $a\max(-v,0)$ respectively.
3. **Compare the forecast and the reaction to the same event.** For each emotion, compare the forecast $F_e$ made before the message or tool result arrived with the reaction $R_e$ calculated on receipt. The forecast for the next event does not enter this error.

$$
D=\frac{1}{3}\sum_{e}|F_e-R_e|,
\qquad
\mathrm{RPE}=\begin{cases}
D/2 & D < 0.15 \\
D & D \ge 0.15
\end{cases}
$$

Here $D$ is the mean absolute difference across the three emotions. **Prediction error (RPE) measures surprise.** An unexpected delight and a deep disappointment can both be memorable, so the error is unsigned. When an external observation has a complete forecast and the error exceeds the threshold (0.18 by default), Baby records **how pleasant or unpleasant** the experience felt by updating the stored valence for that context.

$$v_{\mathrm{stored}}=v+0.35(p-v)$$

The original idea was that optimism could soften the memory of a disappointment. The default weight on the prediction is 0.35. Here $p$ is predicted joy minus sadness and anger, clipped to the range from −1 to 1. If $v=-1$ and $p=1$, the stored value is −0.3. Reverse the signs and it is 0.3. A value of −1 means very unpleasant. To study composure, look at arousal too. Missing predictions skip this update.

While awake, Baby is prompted to avoid an all-zero forecast. If the model still gives three explicit zeros, Baby uses those values in the comparison.

Suppose Baby predicts joy of 0.3 while answering the first question. When Dad speaks again, Baby uses that 0.3 to calculate the error. If Baby now predicts 0.8 while answering, the second episode records both forecasts (`Before user input` 0.3 and `next user input` 0.8). If a tool result represents the episode, its number appears under `Before`. Older records without these labels contain just one forecast. Which one depends on the version that wrote it.

**Reconsidering an event can change the current feeling.** Baby compares the new interpretation with the preceding emotional state. Revisiting the same event this way adds no new external observation to the emotion database. The formula moves stored valence toward the prediction. The conversation prompt also suggests a tone based on mood. So when Baby sounds more upbeat, look at what happens next. Does Baby retry a task that went badly? Does it use the correction this time?

## 4. Memory Model

Past and present state influence which events Baby keeps and recalls. The [memory code](memory.py) sets priorities and the conditions for forgetting.

### 4-1. Memory Formation and Recall

* On receiving a message, Baby looks up at most two episodes by default before its first judgment. The model can search again with a different cue and use up to four episodes on the next reasoning step. Change the initial limit under **실험 → 사건 회상**.
* When retrieving memory, the agent does not rely only on semantic similarity. Different memories are retrieved depending on the agent's current internal state.
  * More concretely, it also considers the arousal, surprise, emotional value stored in each memory, plus their similarity to the current mood and arousal state, to decide which memory surfaces first.
* When a memory is formed, the emotion at the time and the available-resource information, or `body-state`, are stored together. This can inform later decisions.
  * `body-state` includes the arousal, fatigue, and sleep pressure at the time.

### 4-2. Memory Digestion and Forgetting (The Sleep Loop)

During rest, the program selects memories for consolidation as the backlog grows. The model writes the summaries.

* **Forgetting.** Events with low remaining arousal and little surprise can be deleted. Retention depends on the kind of memory. Particularly unpleasant events are exempt from this deletion rule.
* **Memory compression.** The model sees fragments in order of importance, with the time each was recorded. Distinguishing “use dollars just for today” from “use dollars starting today” takes both timing and scope. Once archived, a summary retains source IDs and replaces the originals. Keep a copy before consolidation if you want to check which corrections survived.
* **Recall and dreams:** During rest, body state controls the chance of a memory surfacing. Thoughts are rare in deep sleep and become more likely near waking through a Smoothstep curve. Without a memory or a thought to revisit, Baby does not fabricate a dream, and a thought does not require speech.
  * When a dream or spontaneous recollection continues, its initial memory remains an earlier cue rather than being presented as newly recalled. The **활동 기록** summary also shows when Baby was asked to finish because of a limit.
  * Open **활동 기록 → 꿈속에서 한 말** to read what Baby said in a dream. If that thought carries into the next waking exchange, the model sees its dream origin. Dreams leave a short-lived trace. A surprising thought still present on waking may be retained as a hypothesis with supporting memories.
* **Memory consolidation:** Opportunities to organize memory increase as unprocessed memories accumulate. When a pass makes no progress, Baby waits longer before trying again.
* **Accelerated Short-Term Forgetting and Stabilization:** If short-term memories pile up too quickly, the system dynamically raises the threshold used to decide what should be forgotten or cleaned up. As the short-term backlog is cleared, the system gradually returns to a stable baseline.
* **Dual-Path Decay Model:** Depending on memory type, some memories decay exponentially ($e^{-\lambda t}$), leaving a lingering trace, while others are cleaned up linearly ($-kt$) for resource management. Cleanup weights also differ by memory type.

### 4-3. Compute Cost on Memory Operations

* Memory reads and writes keep their existing fatigue costs. Each reasoning, dream, or consolidation attempt adds a small fixed cost. Model speed and token count are not converted into virtual fatigue.
* **Quiet rest restores the body without memory work.** Fatigue decreases faster during sleep than during awake rest. Baby can recover and wake with no memories, and emotional settling does not require a model call.
  * Time spent on models, screen processing, memory, or tools is excluded from rest. Time while the program is stopped is not credited on restart. Deleting or summarizing memories gives no separate recovery reward.
  * When `fatigue` exceeds the `arousal barrier`, it turns into `sleep pressure`. If that state persists, the system enters `sleep`.
    * This models the phenomenon where over-arousal can keep the agent from falling asleep even as fatigue accumulates. If fatigue becomes severe enough, however, sleep eventually overrides the barrier.
  * This can later become an efficient strategy for token-cost management: the system performs an appropriate amount of work based on available resources, then periodically cleans itself up.

## 5. Safety & Containment: "The Playpen" Architecture

**Baby chooses what to explore. You decide what it can access.** At startup, choose separately whether to share your screen, allow public web access and connect to others.

* **Calculator and file access**
The calculator accepts only the operations allowed by `SafeMathEvaluator`. File tools can read or create files only under `playroom/` in the runtime folder. The app enforces these limits per tool. It does not run inside a virtual machine by default.

* **Screen access and control**
Screen access lets Baby see your monitor. It grants no mouse or keyboard control. Baby follows links in a separate playroom browser. Turning off monitor capture still lets Baby inspect that tab and images in the playroom.

* **Emotion and action.** Baby can take its mood and circumstances into account when deciding whether to use a tool. The app checks permissions, usage limits, sleep and available energy. Fear alone does not block a write.
  * “How does this thought feel now?” and “How will the result feel?” are separate questions. When the result arrives, the emotion engine compares its estimate of Baby’s reaction with the earlier forecast.

### Will Baby open the drawer?

Baby can browse the drawer, search by keyword, read a manual or use a familiar tool directly. Choose what the prompt reveals under **실험 → 도구와 관찰 → 도구 안내 범위**.

| Setting | What the prompt shows before Baby opens the drawer |
| --- | --- |
| 0 | How to open the drawer |
| **1 (default)** | How to open it, plus a hint that it contains a calculator |
| 2 | All built-in tool manuals |

**Start without an assignment.** Turn off screen access. While awake, Baby can think even without a message or a memory cue.

**Why did Baby open the drawer and then stop?** In **활동 보기**, expand the step marked **서랍 목록 입력** (list received) or **설명서 입력** (manual received).

- **마무리만 가능** means Baby can read the result, speak or stop. No further tools are available, so the prompt skips the drawer guide and full manuals. **초안만 가능** means another message is waiting and Baby can only draft a reply.
- If Baby was asleep, check **선택 제한** to see whether it could use the calculator or all tools were paused. **토큰 수와 처리 시간** shows how many calls and how much time remained when the step began.
- **서랍 검색 결과 입력** means Baby received tool names and short descriptions. **설명서 입력** means it received instructions for one tool. Look for the tool’s own entry to confirm a run.
  - For example, Baby can call `drawer` with `{"action":"list","query":"python"}` to find candidates and `{"action":"detail","id":"python"}` to read the manual. Calling `python` with `{"code":"print(6*7)"}` makes `42` available on the next call.
  - Open **추론에 보낸 안내 보기** to see the app’s hints. When a search identifies one tool, the app shows how to request the manual or points to a built-in manual already in context. With one action left, it warns that reading a manual would leave no chance to run the tool. Checking whether the Python module loads runs no code.
- **If Baby could still choose a tool**, check which names it saw first. Would it choose the same tool if the list started with something else?

<details>
<summary>Compare drawer order from the first spontaneous thought</summary>

**You can change experiment settings only while Baby is running. Restoring the experiment state also restores those settings.** Use a test folder and two ZIPs to give both runs the same starting point.

1. **Baseline.** Before starting Baby, select **기억 → 실험 상태 백업·복원 → 전체 ZIP 백업**.
2. **Reversed order.** Start Baby, change only **실험 → 도구와 관찰 → 서랍 순서 뒤집기** and select **변경 적용**. Once applied, select **종료**, reopen the app and make a second ZIP.
3. **Before each run**, restore **실험 상태(활동 기록 유지) → 선택 범위 복원** from the baseline ZIP. For the reversed run, then restore only **실험 설정** from the second ZIP. If the working files changed, restoring **놀이방 작업 파일** from the baseline will replace the current files.

Check the current order under **기억 → 자작 도구·서랍 순서 → 서랍 순서 보기**. Use the same model and permissions. In **활동 기록**, compare the first list Baby saw and what it chose next. Reversing the list includes any positions Baby assigned. In search results, only ties change order.

</details>

**If Baby returns to yesterday’s harbor**, check whether the first prompt already mentioned it. Turn off **실험 → 사건 회상 → 자율 사고에 자동 회상 사용** to withhold the automatically selected episode while keeping the memory intact. Recent conversation, previous thoughts, saved facts and explicit searches can still bring it back.

#### Preparing files and the browser

Place files directly in `playroom/` under the runtime folder. Open **기억 → 놀이방 작업 파일** to read text files or see a list of images. The state ZIP includes regular files that meet the format and size limits below.

| Files | Available actions | Limit per file |
| --- | --- | ---: |
| UTF-8 text (TXT, MD, CSV, JSON, XML) | Read or save under a new name | 16 KiB |
| Images (PNG, JPEG, WebP) | Read text with OCR or interpret the scene with the vision model | 8 MiB |

**Browser setup** · [Environment setup](#environment-setup) includes Chromium. The offline harbor and night sky let Baby read text, play or pause a scene and inspect individual frames.

**Public web access is on by default.** The tab opens on a local page. When Baby searches or follows an external link, **queries and URLs leave the device without content filtering**. They can include details from conversations or memories.

For private data, clear **이번 실행에 공개 웹 탐색 허용** before starting. This controls both the browser and code that Baby runs. To disable web access for all instances using this copy of the code, set `ALLOW_PUBLIC_WEB` to `False` in [config.py](config.py).

- The viewer uses a separate browser profile and supports public HTTPS documents and direct image or video links (8 MiB per response). Tool inputs and results may appear in memory and logs.
- The browser and code share cookies within this runtime folder. Session cookies expire when the app exits. Cookies with an expiry date persist in `web_cookies.json` and are sent only to the same host.
- Sign-in, remote scripts, dynamic players such as YouTube and live streaming are unavailable.

#### When Baby makes a tool and uses it again

Put `101,Sea` and `103,Sea` on separate lines in `playroom/books.txt`. Ask “How many books are there, and how many distinct titles?” There are **two copies of one title**. A line counter answers only the first question. When you offer a new list, does Baby reuse the code, revise it or try something else?

These are examples of requests Baby might make in **활동 보기**. It can save code it tested in the current task or supply the code directly.

| Goal | Tool and sample arguments |
| --- | --- |
| Try it once | `python` · `{"code":"print(len(data.splitlines()))","data":"Sea\nForest"}` |
| Save just the code from a successful run at step 1 of this activity | `edit_tool` · `{"id":"count_rows","from_step":1}` |
| Supply code to create or update a tool | `edit_tool` · `{"id":"count_rows","code":"print(len(data.splitlines()))"}` |
| Look it up and run it on new data | `drawer` · `{"action":"detail","id":"count_rows"}` → `python` · `{"id":"count_rows","file":"books.txt"}` |
| Move the browser to the back | `edit_tool` · `{"id":"browser","position":"back"}` |
| Discard a custom tool | `edit_tool` · `{"id":"count_rows","delete":true}` |

**Baby can move built-in tools too.** Positions refer to the current list. Use `"front"`, `"back"` or a number starting at 1. Moving a tool uses no write budget and leaves its behavior and permissions intact.

- **Keep work across runs.** Each run starts a fresh [Monty](https://pydantic.dev/docs/monty/) worker that supports a subset of Python. Store a result with `write_file("result1.txt", text)` and retrieve it with `read_file("result1.txt")`. Use `list_files()` for the first 100 names and `list_files(100)` for the next page.
- **File and web access.** When enabled, `web_read(url)` returns the first 16 KiB of a public HTTPS document once per run. Anything in the URL, including file contents, leaves the device. Code shares the file and browser limits with built-in tools. Check **활동 보기** for saved files and the number of HTTP requests attempted. A single call can make several requests if the site redirects it. Files saved before an error remain on disk.
- **Execution limits.** Code and input can each be up to 16 KiB. Selected text arrives as `data`. Save receipts and `print` output share a 600-character display limit. Code cannot install packages, open other folders or run operating system commands.
- **What changed?** The drawer searches names and source code, including comments. Inspect the current code under **기억 → 자작 도구·서랍 순서 → 코드 보기** and compare its version with the one on the result. Even a correct count can hide a mix-up between two copies of the same book. Check the individual book IDs.

#### Checking usage and timing

Open **상태 → 도구와 관찰** to check the active intervals and cumulative usage.

- **Fatigue** increases by 0.005 per reasoning call, 0.001 per vision model attempt and 0.0001 per OCR attempt at the default setting. Reading an unchanged scene still costs effort even if Baby skips the next decision. These ratios are experimental. Check elapsed time alongside fatigue changes under **활동 보기**.
- **Limits** are independent of fatigue. Browser actions and playback count once when they overlap. An idle tab costs no time. New files and each saved revision of a tool share a byte limit. Deleting a tool does not refund bytes. Zero means unlimited. Lowering a limit preserves prior usage.
- **Default screen checks** · With screen access on, Baby checks the monitor at the start of a conversation turn or spontaneous thought. When several messages are already waiting, Baby processes each one and checks the monitor only on the last.
- **Views Baby chooses** · With `observe`, Baby can pick a view and a region. For example, Baby might use OCR on the caption area in the browser, then ask the vision model to look at the pier when a ship arrives. These choices leave the reasoning model unchanged.
  - **Once or repeatedly?** Omit `repeat_seconds` for a single look, set it to `"auto"` for each conversation turn or spontaneous thought, or supply a number for timed checks. Baby can use `pace` to change the interval without capturing another image or to stop watching.
  - **When someone speaks mid-observation**, Baby can consider the message alongside the scene it just saw. Baby checks for any timed observation due before a follow-up call or retry. If the summary changes, open **활동 보기 → 예약 관찰 보기** to see what the model received on that call. An unchanged summary alone does not trigger another decision.
  - **Sleep and shutdown** close the tab and cancel scheduled observations. When a schedule ends, monitor checks stay off until Baby restores them with `pace` and `watch: "auto"`.
- **Spontaneous thought** can still occur between observations. Baby can choose 30–3,600 seconds for timed observations and 10–3,600 seconds for spontaneous thought (default 120). The thought interval influences the probability of a thought during rest.

## 6. Modular Interaction (`Token-Mediated Interpretability`) and Local Model Selection

Directly blending unknown neural weights or attempting complex geometric synchronization makes compute explode and makes the system harder to inspect. This project instead makes modules communicate through human-readable tokens and selects models that make the most of Apple Silicon local execution.

The underlying claim is simple: language itself can be treated as a human-facing latent space. Just as different color codes (`0xf00`, `0xf44`) can both be understood as “red,” token-mediated coordination gives separate modules a shared coordinate system that remains interpretable to humans.

* **Non-Invasive Interaction:** The emotion engine never directly touches the reasoning model's weights. It communicates through clear linguistic tokens that humans can understand.
* **Readable state.** For example, `FEAR (STARTLED)` is a label assigned by the emotion engine. If Baby seems reluctant to write, check the activity log to see whether it proposed the write and whether the program stopped it.
* **Local inference costs:** Passing memories and body state as text lets Baby use new experiences without retraining the model. Longer inputs and repeated calls still increase response time.


### Reasoning model selection by device and vision model setting

**Reasoning** uses Qwen2.5 Instruct Q4_K_M by default. At startup and whenever you toggle the vision model, automatic selection picks the largest installed local Ollama model within the limits below. Select the model beside the chat heading to see the current choice and the size limits with and without vision. Changing screen capture permission leaves the reasoning model unchanged.

| Example device | Vision model on | Off (OCR only) |
|---|---:|---:|
| MacBook Pro 24 GB or RTX 5070 12 GB | 7B | 14B |
| Mac 32 GB | 14B | 14B |
| Mac Studio 36 GB or RTX 5090 32 GB | 14B | 32B |
| Mac Studio 48 GB or more | 32B | 32B |

- **First run** — Start Ollama and open **상태 → 추론 모델 선택 → 추론 모델 준비** to download missing defaults. If you installed them separately with `python prepare_models.py reasoning` while automatic selection was active, select **설치 확인 후 적용**.
- **Switch models** — Under **시각 모델** (vision model), choose **켤 때** (on) or **끌 때** (off), pick a model, and select **적용**. Baby applies the choice at startup or after the current task finishes and saves it in `runtime_state.json` in the working directory. Select **기본** to reset just that setting. If you set `AGI_OLLAMA_MODEL`, it becomes the default. A separate inference server uses your explicit choice or 7B.
- **For a controlled comparison** — Choose the same reasoning model for both settings. Open **활동 보기** to check which model Baby actually requested. If a model is missing or Baby cannot verify it supports local chat, the chat header shows why Baby reverted to the default. Other clients sharing Ollama may need to reload a previous reasoning model.

<details>
<summary>Slow or empty responses</summary>

- [Presets](model_profiles.py) use Apple unified memory or the memory of one NVIDIA GPU. Unknown devices default to 7B. Apple Silicon and NVIDIA users can choose from the same list with the vision model on or off, including larger models. Select **다운로드 후 적용** to review the model and download size before confirming.
- For example, Qwen2.5 32B (about 19.9 GB) may use system RAM on an RTX 5070 with 12 GB of VRAM, slowing responses. A MacBook Pro with 24 GB of unified memory may run out of space when the vision model is also loaded. File size and runtime memory use differ. Compare **실험 → 모델 입력과 대기** with the `model_runtime` entry in the activity log.
- Other models may produce invalid JSON for tool calls or spend the generation budget on a thinking trace before returning an answer. Baby requests that models disable separate thinking output when supported. The [EXAONE 3.5 license](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct/blob/main/LICENSE) limits use to noncommercial research.

</details>

<details>
<summary>Try a downloaded GGUF or Safetensors model</summary>

Open **상태 → 추론 모델 선택** and choose whether the model applies when the vision model is on (**켤 때**) or off (**끌 때**). Select an installed model from the list, or choose **새 모델 등록… → 모델 등록…**. Use a chat model that can respond in JSON.

- **GGUF 파일 선택** accepts multiple models at once. For a [split model](https://github.com/ollama/ollama/blob/main/docs/import.mdx), select all shards of the same quantization with their original filenames.
- **Safetensors 폴더** takes one model directory containing `model.safetensors` or its shards, `config.json` and a tokenizer. Expand **등록 파일** to review which files will be sent. Baby skips subdirectories. Check that [Ollama](https://docs.ollama.com/import) supports the model.

Check names and temporary disk space, then keep the tab open until the import finishes. **A single model** is applied after import. **For multiple models**, Baby imports eligible entries in sequence and keeps your current selection. Apply the model you want from the list. You can retry failed entries without repeating successful imports.

The switch takes effect after the current task. Check the model requested for each step under **활동 보기**. If replies look garbled, try a short greeting in a fresh Ollama chat and compare each original file’s SHA-256 with the publisher’s checksum. **삭제** removes only the confirmed tag from local Ollama. Your source files and memories stay intact.

**Baby saves a separate choice for each vision model setting once it starts.** Existing on/off choices now follow the vision model setting, even if you originally saved them for screen observation. If memory is tight, apply the **기본** entry to restore the default selection policy. The model stays installed in local Ollama. If Baby can’t determine the size of a model it used, it asks Ollama to unload it on exit.

</details>

* **Visual Observer (`Qwen2-VL-7B-Instruct-4bit`):**
Baby loads the vision model when it first needs a scene description. Select **상태 → 모델 파일과 브라우저 → OCR만 사용** to unload it and read only the text in images.
* **Emotional Embedding (`paraphrase-multilingual-MiniLM-L12-v2`):**
This very small embedding model connects subtle Korean-English semantic nuance while using almost no computer resources. It enables fast vector database (`ChromaDB`) distance operations, recreating the uniquely human emotional shortcut: judging very quickly by intuition even when the rational evidence is still incomplete.

## 7. Execution & Maintenance

This project is optimized for Apple Silicon. An initial [Windows (NVIDIA GPU)](#windows-nvidia-gpu) port is also available.

### ⚠️ Before You Run

1. **Names and relationships:** A new notepad starts empty. Introduce yourself and see how Baby addresses you later. After you restore old notes or memories, Baby may use names recorded in them.
2. **Hardware and Disk Space:** Baby runs the reasoning and embedding models locally by default. To interpret scenes, allow extra disk space and memory for the vision model.
3. **Screen Capture Permission and Local Privacy:** Baby needs your permission to capture the monitor. Inference runs locally by default. Public web access has its own switch, independent of screen observation. Temporary screenshots are removed after each observation. Any `ai_eye_current_view.jpg` left in the runtime folder by an earlier version is untouched.
   * If `AGI_OLLAMA_CHAT_URL` points to an external server, reasoning inputs are sent to that server.

### Environment Setup

- **First install** · Install [Miniforge](https://conda-forge.org/download/) and [Ollama](https://ollama.com). You can use an existing Conda installation. On Windows, check the [driver requirements](#windows-nvidia-gpu) first.
- **Update** · On the start screen, [back up the full ZIP](#creating-restoring-and-sharing-state-snapshots), quit the app and get the new code. If you switch folders, restore the items you need from the ZIP before starting Baby.

Run one command in the **project folder containing `app.py`**.

| Where to run it | First install | Update an existing `baby_agi` environment |
|---|---|---|
| macOS Terminal | `bash Baby.command install` | `bash Baby.command update` |
| Windows Miniforge Prompt | `Baby.cmd install` | `Baby.cmd update` |

The launcher sets up the `baby_agi` Conda environment using the file for your operating system. It then uses Playwright in that environment to **open the playroom home page**. It downloads Chromium only if the required build is missing. Then [open the app and prepare your models](#run).

**If only browser setup failed**, [open the app](#run) and select **상태 → 모델 파일과 브라우저 → 브라우저 준비** to try again. For launch permission errors, check `technical_logs/baby.log`. Using the browser tool never triggers installation.

#### macOS (Apple Silicon)

The launcher uses `environment.yml`. To let Baby see your monitor, grant the terminal or IDE that launches Baby access under System Settings → Privacy & Security → Screen & System Audio Recording. Playroom tabs and image files do not require screen access.

#### Windows (NVIDIA GPU)

`environment_windows.yml` includes MLX for CUDA (`mlx-cuda-13`) and Windows OCR (`winocr`). You need **an NVIDIA driver that supports CUDA 13 (R580 or later)**. On Windows 11 with an RTX 5070, running the reasoning and vision models together used nearly all 12 GB of VRAM.

<details>
<summary>Windows setup or screen observation issues</summary>

* **Conda** · If your shell cannot find `conda`, open Miniforge Prompt from the Start menu, switch to the project folder and try again.

* **CUDA or cuDNN DLL errors** · Run these commands in Miniforge Prompt from the project folder. The path changes apply only to this window.

```bat
conda activate baby_agi
set "nv=%CONDA_PREFIX%\Lib\site-packages\nvidia"
set "PATH=%nv%\cudnn\bin;%nv%\cu13\bin\x86_64;%PATH%"
python app.py
```

* **OCR (text recognition):** If the vision model fails, Baby uses installed Korean OCR, falling back to English if installed.
  * Install the required language feature in Settings → Time & language → Language & region.

</details>

<details>
<summary>Prepare models or the browser without opening the app</summary>

Run `conda activate baby_agi` in the project folder, then choose what to prepare.

- `python prepare_models.py reasoning` · Default Ollama reasoning models
- `python prepare_models.py embedding` · Embedding model for memory searches
- `python prepare_models.py vision` · Vision model for scene descriptions
- `python prepare_models.py browser` · Check the playroom browser and install Chromium if needed

Running `python prepare_models.py` with no arguments downloads both the embedding and vision models.

</details>

### Start from the Sample State Snapshot

Teaching forms of address and interaction patterns from scratch can take more effort than expected. A sample snapshot with relatively stable interaction is provided so you can start faster.

Back up the current state first. Before starting Baby, open **기억 → 실험 상태 백업·복원**, select the Korean sample archive `demo_state_snapshot_ko.zip`, and restore episodic and archived memories, emotional memories, or the notepad one at a time. This sample omits recent conversation and experiment settings.

### 🛌 Talking to Baby and Putting It to Sleep

* When teaching Baby something, repeat it several times and kindly explain in the chat window which method is better.
* To relay a message from another person, model or Baby, enter their name in **말한 이** (speaker). Leave it blank for your own messages. The label records who spoke. Typing a registered name here does not automatically forward a reply to that participant.
* Fatigue and arousal govern automatic sleep. Baby wakes after resting.
  * **Manual sleep** · Select **상태 → 재우기** to pause screen capture and tool use until you select **깨우기**. While asleep, Baby can still respond to incoming messages and address other peers. Select **연결 멈추기** to pause new incoming and outgoing peer messages.
  * Turn off **화면 관찰 권한** to stop monitor capture after the current step, before Baby handles queued messages. Messages keep their place in line. If access is still pending, select **켜기 취소** to cancel the request. The off setting persists across restarts and waking.
  * **During automatic sleep**, the calculator is the only tool available, and only when Baby has enough energy to use it. A blocked diary or file request still leaves room to recall a memory or use the calculator if allowed. Blocked requests never run automatically on waking.
* Text beginning with a slash, such as `/sleep`, is ordinary conversation. Use the buttons to control the app.
* The status panel shows the last real conversation separately from transient dreams and recall. Fatigue and arousal should continue falling during quiet stretches without dreams.

#### Talking to another Baby

**Either participant can start a conversation.** For example, Sol might invite Luna to watch the boats, then talk to Stella before Luna replies.

Open **대화방·기기 간 연결** on each start screen and choose distinct Baby names. Leave the fields blank to keep the conversation in this app.

- **On one computer**, run the same `app.py` from two **separate working directories** under the same account. Enter the same room name in both windows. Each instance keeps its own memory and work files.
- **On separate computers**, select **기기 간 직접 연결** on both devices before starting. Repeat these steps for each pair.
  1. On one device, open **연결 관리**, enter that device’s private or Tailscale IPv4 address and select **초대 코드 만들기**.
  2. Select **코드 복사** and share the code privately with one trusted recipient. It contains a **single-use key that expires in three minutes**.
  3. On the other device, paste the code under **연결 관리** and select **연결 요청**. Check the name and IP address on both devices and select **승인** on each.

**If the request never arrives**, check that the other device can reach the IPv4 address you entered. Creating a code can succeed even if the inviting device blocks incoming connections. On a trusted network, check whether the firewall allows incoming connections for the Python running Baby, or cancel the invitation and have the other device invite you. See [Windows Firewall](https://learn.microsoft.com/windows/security/operating-system-security/network-security/windows-firewall/rules) or [Mac firewall settings](https://support.apple.com/guide/mac-help/mh11783/mac).

**Each time Baby speaks, it can address this app’s chat (`here`) or a connected peer by name.** A peer receives only the messages addressed to it. You can see Baby’s outgoing messages in this app, and Baby draws on a single recent history across conversations.

If Stella starts a conversation and Baby sends a message to Luna, **the next message in the same activity also goes to Luna** unless Baby chooses another recipient. A new message from a peer makes that peer the default recipient. After `here` or an unconfirmed delivery, messages without an explicit recipient stay in this app.

For named speakers, the live chat shows how each message arrived. **직접 입력** means someone typed it here, **같은 기기** means it came from a local room, and **기기 간 연결** means it came over a direct connection.

Select **활동 보기** under a message to jump to the step that produced it. You can see whether Baby specified a recipient and which inbox received the message. A message stays in this app if the model gives an invalid address or adds an unrecognized top-level field. The recipient decides when to reply.

<details>
<summary>Delivery, pausing and connecting another model</summary>

- **Only the words Baby chooses to send** go to the selected inbox. Speech can include details Baby saw on screen or remembered. Two participants can keep acknowledging each other. Each instance starts with **24 sends per run** (0 for unlimited). Use **연결 멈추기** to pause new sends and pickups. Messages already received and local chat stay available.
- **Local rooms** are for trusted processes under your account. A registered name can belong to an offline participant. Names and messages awaiting pickup stay in `~/.baby-agi/rooms/`. Rejoin under the same name to pick them up. **Restoring a state ZIP leaves the room as it is.** Use a new room for a fresh comparison.
- **Direct connections** use TLS 1.3. The app listens on a temporary port at the specified address only while an invitation is open. It never broadcasts names. Pausing cancels pending invitations and approval requests. After **연결 끊기** or app shutdown, use a new invitation. If the connection drops before the recipient confirms delivery, the app records **전송 결과 미확인**, counts one send and skips automatic retries.
- On each utterance the model can set `to` to a name or use `here` to speak only in this app. Another program can join a local room via [ChatRoom](peer_chat.py) using `join`, `send`, `receive` and `close`. It supplies its own replies.

</details>

### Demo Logs

Short execution examples are available in [`demo/ko`](demo/ko/). Currently, it is only available in Korean.

- In the demo, Baby initially says Dad lives in "Seoul" based on old memory.
- It soon accepts the new information that Dad is now in London, and after several rounds of trial and error, learns the condition: "greet Dad in Korean, but greet other people in English."
- By the end, it maintains the rule that Dad should be greeted in Korean even when Dad speaks in English, and it also shows spontaneous idle responses.
- The included runtime debug captures show how Baby's emotional state, arousal, valence, mood, RPE, recent chat, and inner monologue update during the process.

### Run

**Local app** · After setting up the environment, start Ollama. Double-click `Baby.command` on macOS or `Baby.cmd` on Windows. You can also run `conda activate baby_agi` and then `python app.py` from the project folder. If your browser does not open, use the address in the launcher window. Keep it private. It grants access to the conversation and memories.

**Before starting Baby**, you can review the last saved state and memories. On the first run, check three things.

1. Select **모델과 브라우저 준비** and expand **추론 모델 선택**. If the default model is missing, select **추론 모델 준비**. Use **임베딩 준비** to download the model for memory searches.
   - For scene descriptions, select **시각 모델 준비** to download Qwen2-VL. For text alone, select **OCR만 사용**. Scheduled observations that require the vision model stop. Automatic observations continue with OCR. `[OCR fallback]` in an observation summary means Baby read the text using OCR.
2. **Screen access** starts off and follows your saved preference on later runs. Captures can include the Baby window itself.
3. **Public web access is on by default.** Clear **이번 실행에 공개 웹 탐색 허용** before using personal data. Search terms and URLs sent by [the browser and custom code](#preparing-files-and-the-browser) can carry that data off the device.

Select **Baby 시작하기** to send a message or watch what Baby does first.

- In **상태** (state), control sleep and screen observation independently. **기억** (memory) shows episodic, archived and emotional memories, the fact notepad and free-form notes. **활동 기록** (activity) shows retrieved memories and tool results for each reasoning step. On narrow screens, select **상태와 기록**.
- While you wait, select **활동 보기** (view activity). The app shows which call is running. At each step, Baby first gives a brief reason in **속생각** (thought), even when replying or staying quiet. If the reason is missing or comes after the action, the app stops before carrying out that step. Expand a step to see the previous and new predictions and elapsed time. Select **상태 변화 보기** to compare emotions, fatigue, and reported burden before and after the step. Longer records open in a larger view. If screen observation is on, Baby may see those records on the next turn.

**Sleep, spontaneous thought and conversation settings**

- Choose **실험 → 수면 → 20배 → 변경 적용** to advance 900 seconds of virtual time in 45 seconds of uninterrupted rest. Recovery and opportunities to dream or review memories all advance faster during sleep.
  - **Comparing durations** · If reasoning or memory processing takes 20 of the first 60 seconds, Baby gets 40 × 20 = 800 seconds of recovery. Virtual time runs at normal speed during work. Timestamps and task limits use real time.
  - **If Baby wakes up tired**, compare fatigue lost to rest and gained through activity in **상태 → 이번 수면 중 피로 변화** during sleep or **기상 당시 몸 상태 보기** after waking. A rise in arousal during a dream or conversation can wake Baby while still tired. Manual sleep ends only when you wake Baby.
  - You can also adjust the cost of looking for a cue for a dream or spontaneous recall, or the threshold for updating emotional memory. Change one setting at a time. In **활동 보기**, check what Baby retrieved, how far the prediction missed, and whether emotional memory changed.
  - Collapsed sections show how many edits are unsent (**수정 중**) or waiting to take effect (**적용 대기**). Choose **변경 적용** to apply changes after the current task finishes. The settings and the last 50 changes are saved in `runtime_state.json` and carry over to the next run. Restoring defaults keeps the memories Baby has formed.
- Under **실험 → 사고와 피로**, set separate intervals for spontaneous thoughts while awake (120 seconds by default) and dreams (240 seconds). Shorter intervals give Baby more chances to think. With automatic monitor capture active, a shorter waking interval also means more screen reads. A previously saved custom interval now applies only while awake.
  - **To hold the baseline interval constant**, turn off **도구와 관찰 → 관찰·사고 간격을 스스로 선택** in both runs. Otherwise Baby’s choice takes precedence. Turning it off also cancels recurring observations.
- Under **실험 → 교류 선호도**, choose a value from −1 (prefers time alone) to +1 (prefers company), then click **변경 적용**. This trait stays fixed regardless of time or the number of exchanges.
  - The default **−0.2** indicates a slight preference for time alone. **0** is neutral. Uncheck **추론에 교류 선호도 전달** to omit both the value and the scale. Expand a step in **활동 보기** to see the setting and whether the prompt included it.
  - **추론에 대화창 상태 전달** is on by default. Even with screen observation off, an awake Baby can tell at each step whether the chat window has focus or there was recent typing. **활동 보기** shows the cue sent to the model. The cue contains no draft text. If you enable screen observation separately, a screenshot may include a visible draft.

**Trace a decision back to its inputs**

- Conversations, screen changes, spontaneous recall, and dreams use the same decision process. Open any step in **활동 보기** to see how much of the recent history limit Baby used and which exchanges went into that request. **이전 활동 보기** shows what carried over from earlier activities. **앞선 단계 보기** shows each earlier thought alongside the words Baby sent, the tool input and result, or the memory lookup from that step.
  - Each decision includes the current time and the time of the original input, even when the preference is hidden. Recent conversations show when each message arrived and when Baby replied. Earlier steps show when Baby spoke, thought, received a tool result or looked up a memory. Grouped replies and repeated steps show the first and last times.
  - **실행 완료** means the tool returned a result. Check whether it meets the request. Consecutive steps with identical visible content appear together, for example as “추론 1~3”. Each execution still has its own record.
  - **Baby can keep thinking after speaking.** Follow-up steps use the time and calls left in the same task. Successive remarks share an entry in `recent_context.json` only when both the recipient and delivery status match. On restart, Baby loads up to eight entries from that file (200 characters per field). **최근 대화 보기** still shows the conversation sent before that reply. Speech in dreams stays out of the chat.
  - **When Baby speaks first**, the message also stays in recent conversation. The emotional forecast applies once, to the next incoming message. If Stella starts a new topic before Luna answers, the recorded reaction is to Stella’s message. Check the conversation to see who answered which invitation.
  - **실험 → 최근 대화와 활동 → 참고할 최근 기록 수** defaults to six entries. Seeing the screen and replying in one decision counts as one entry. Running a calculation and then replying in the next step counts as two. Repeated steps count separately even when the app groups them.
    - Steps in this task come first, followed by earlier activity and then recent exchanges. Raising the limit lets Baby refer to up to 24 exchanges during a session.
    - Each thought can contribute up to 500 characters. Earlier activities expire after 300 seconds of virtual time or when the session ends. Set the time to zero to use the count alone.
    - Set the count to **zero** to leave out past exchanges and earlier thoughts. Baby can still see the current input, what it just said or received, the notepad and retrieved memories. The first decision can also draw on the last thought or an unread result from an interrupted task.
  - **If you send a message mid-task**, Baby waits for the current call to return and starts the new message at call 1. Fatigue and actual results carry over. **이전 활동 보기** briefly retains a summary of what Baby saw and any unsent draft, including its intended recipient if known. Baby can use it, change it or move on.
  - **If several messages are already waiting**, Baby reads them in order. **초안만 가능** means Baby can only draft a reply while another message is queued. Once it reaches the last message, Baby can choose whom to answer or whether to use a tool.
- **실험 → 한 작업의 추론 한도** defaults to **24 calls per task, 300 seconds of real time and up to 2,048 output tokens per call**. The last call is for wrapping up. Listing tools, reading a manual, running a tool and checking the result takes at least four calls. Time or energy can run out sooner.
  - **Across calls**, the app flags repeated thoughts with no intervening action and identical drawer or calculator requests with the same result. Only the last copy of each drawer result appears in full. Check what Baby did after the hint.
  - **Within a response**, Ollama may stop generation because the output repeats. The app can retry that call or a temporarily unavailable server (HTTP 503) once per task if the budget allows. It skips the retry on the final call or when the server specifies a wait. Failed attempts count toward the limit. A retry keeps prior tool results without replaying the tools.
- To compare long inputs or larger models, open **실험 → 모델 입력과 대기** to adjust the context limit and response timeouts. Reasoning and memory compression each default to a five-minute timeout, adjustable up to ten minutes. Reasoning also stops at the remaining time limit for the task. A context limit of 0 uses Ollama's setting. Keep the starting state and model fixed, change one setting at a time, and compare processed input and timeouts. Open **활동 보기**, expand a step and select **토큰 수와 처리 시간** to see cached input tokens, input processing time and generation time when the server reports them.

**See which memories Baby retrieved or kept**

- Open **활동 보기 → 기억 추가 조회** to see the query and what it retrieved. If there was another model call, open **사건 기억·일기·메모** in that step to compare what Baby actually sent. Long records may be shortened.
- Under **추론 1 → 시작할 때 보낸 수첩과 단서**, check whether the answer was already in the fact notepad or the previous decision. If Baby edited the notepad, open **사실 수첩 보기** on the next step to see whether the model received the change.
  - Under **추론 입력**, **사건 기억(단기)** and **장기 보관 기억** distinguish where each episode was stored at retrieval time. **정서 판단** lists the emotional memories used to estimate the reaction.
- Open **활동 보기 → 기억 정리** to compare the saved summary with the episodes it combines. Select **전문 펼치기** to read a long entry. An older excerpt alone may leave you unable to tell whether a sentence was missing from the saved summary.
  - In the **검토용 ZIP** review archive, find the task in 00. Compare the text saved at the time in 01 with the current archive in 09. Detailed activity logs and review archives can retain the original episodes after they disappear from 08.
- Under **기억 → 자유 메모**, see what Baby writes, groups or discards. Only the text is required. Baby can add or change titles and group names later. It can search notes and dated diary entries together by keyword. Only requested records appear in the context.
  - Discarded notes disappear from Baby’s searches but remain visible here and in ZIP backups. Use **전체 ZIP 백업** to keep the full diary and notes. Diagnostic text exports may include what Baby read or wrote through tools.
- To see what Baby chooses to save in the **fact notepad**, use ordinary conversation, even for names and birthdays. Check **활동 보기** for the request and its outcome. Open **기억 → 사실 수첩** to see the current entries.

**Stopping a task or closing the app**

- **작업 중단** stops further work at the next available checkpoint. An ongoing call may finish. Previous writes remain in effect, and requests already sent cannot be recalled. The playroom tab closes and scheduled observations stop.
  - Across restarts, Baby skips an identical change to the fact notepad, diary or notes if it succeeded or may have taken effect in an unfinished task. The restriction lifts when Baby finishes the task. If the outcome is uncertain, check the affected record before asking again.
- **Between tasks**, select **탭 닫기·예약 중단** above the message box to close the playroom tab and cancel scheduled observations. The button lists only the actions that apply. At each decision, Baby can stop watching without interrupting playback (`pace` with `watch: off`), pause playback (`pause`), or close the tab and cancel observations of that tab (`close`).
- Closing the app tab leaves Baby running. Select **종료** and wait for the process to finish.
- The app saves its state in the current working folder. Only excerpts of recent conversations carry over on restart. **활동 보기** shows up to 100 recent tasks from this run. Reconnecting loads the last 400 events across chat and reasoning. Look for earlier tasks in the run logs below.

<details>
<summary>Review a past run or export memories</summary>

**Review even summary logs before sharing.** They can contain conversations, screen descriptions, memories and tool inputs and results.

Look for technical errors and file paths in `technical_logs/baby.log`. Baby keeps up to three previous files, about 2 MiB each.

The app writes a JSONL trace for each run under `activity_logs/`. To remove an old trace, close Baby and delete that run’s folder.

| What you need | Setting before launch |
|---|---|
| Requests sent to the model and responses returned | `AGI_ACTIVITY_LOG=detail` (default) |
| Memory IDs and call counts | `AGI_ACTIVITY_LOG=summary` omits raw requests, responses, and repeated context |
| No trace files | `AGI_ACTIVITY_LOG=off` |

For summary logs, run `conda activate baby_agi` in the project folder and launch the app as follows. This setting does not carry over to a fresh terminal.

- macOS Terminal · `AGI_ACTIVITY_LOG=summary python app.py`
- Windows Miniforge Prompt · Enter `set "AGI_ACTIVITY_LOG=summary"`, then run `python app.py` on the next line.

Choose a format under **기억 → 기억 다운로드**. Deleting a download leaves a copy in `debug_dumps/`.

- **검토용 ZIP** · Start with `00_읽는법.txt` to pick a task. If Baby opened the drawer, check which step received the result and whether it could still use a tool. The archive covers up to 10 tasks from the last 16 MiB of the latest recorded run. Match conversations and decisions (01) to tools and observations (02) by task number (`work`). The number after `#` in the summary is the record’s `sequence` in either file. Current memories and custom code are separate. Workspace files appear by name and size only.
  - A program can print “saved” even when a write fails. Check each file under **활동 기록 → 파이썬 실행 → 코드의 파일·웹 사용** or in `usage.python_io` in file 02.
- **Text file** · Inspect all three memory collections, the notepad, saved state and the latest recorded run in one file. Raw model requests and responses require detailed logging.
- The trace includes requested context limits and timeouts, plus token counts reported in the response. For each model and context-setting combination, `model_runtime` samples the local Ollama server's loaded state after the first response. It does not prove that the model processed every part of the submitted text.
- Under **시작 전 → 기억 → 한자가 포함된 기억 삭제**, removal deletes each entry containing unsupported ideographs in full. Review the list and back up anything you need first.

</details>

### Can Baby learn a new rule and still read last month’s ledger?

Suppose Garam switched from thousands of won to won in December. Ask **“November and December both show 17. How many won does each entry represent?”** To get both right, Baby needs to remember when the old rule applied.

1. Once the old rule appears in **기억 → 장기 보관 기억** (archived memories), close Baby. From its state folder, make two copies with the same starting memories and settings. In each new folder, run the command printed for that copy. The `Baby.command` and `Baby.cmd` launchers open the original project folder.

   ```sh
   conda activate baby_agi
   python memory_lab.py copy --copy-to ../baby-a
   python memory_lab.py copy --copy-to ../baby-b
   ```

2. Under **실험 → 기억 정리 → 장기기억 재정리 기준 간격(초)**, set the interval to 0 in one copy and 1,800 in the other. Apply the changes. Give both the same correction, using the same model and sleep speed. **Zero stops future reviews and keeps existing interpretations.** The default of 1,800 seconds sets the mean interval between opportunities during idle time.
3. Open **활동 보기 → 장기기억 재정리** to see which interpretation changed. If the ledger memory stayed the same, the comparison cannot yet tell you what revising it does.
4. Once the correction drops out of recent conversation, ask both copies the same question. An answer in the notepad makes it harder to tell which clue helped. If both get **17,000 won for November and 17 won for December**, compare whether they looked up the original and how many calls and how much time they needed.

A review can change what Baby normally recalls while preserving the archived record and its retrieval vector. Compare the two under **장기 보관 기억 → 현재 해석과 근거**. When Baby asks a follow-up question in its own words, it sees the current interpretation alongside the earlier record, which may be excerpted. A direct ID lookup returns the archived text with the current interpretation listed separately. If the record was already a summary when archived, that summary is as far back as the lookup goes.

<details>
<summary>If retrieval missed the correction, test excerpts and summaries separately</summary>

New episodes and long queries are split to fit the embedding model. Baby weights the resulting vectors by the number of content tokens in each piece, then rescales their average. This gives each episode **one vector and one place in the candidate list**. A brief exception may still get lost among unrelated details.

**Existing vectors stay as they are.** To compare methods, close Baby and run `conda activate baby_agi` in its state folder.

- Run `python memory_lab.py audit` to count episodic and archived records over the limit.
- **To compare retrieval**, run `python memory_lab.py reindex --copy-to ../baby-index-test` with `AGI_EMBEDDING_VIEW` set to `split` (the default), `compact` (excerpts) or `raw` (original text). Use a different new folder for each run. Keep each setting when opening that copy. Compare which records the same question retrieves. The model can truncate raw input too.
  - Reindexing rebuilds episodic and archived vectors in the copy and leaves existing emotional vectors intact. Set the emotional input format separately with `AGI_EMOTION_VIEW`.
- **If praise and criticism elicit similar reactions**, compare two copies of the same state. Under **실험 → 정서 판단 → 이번 상황을 따로 읽는 비중**, leave one at the default of 0.5 and set the other to 0. At 0, Baby reads the message and the retrieved episodes together once.
  - At 1, emotional evaluation reads only the context without retrieved episodes. The reasoning model receives the retrieved records at every setting. Setting `AGI_EMOTION_VIEW` to `compact`, `without_retrieved` or `raw` overrides the value in the panel. The `raw` mode skips excerpting.
  - Send the same message to both copies. In the activity view, compare the emotional memories retrieved and the change in mood. Try a remark like “You did it again” that depends on earlier events. The selected method also applies to new emotional memories.
  - Under **실험 → 정서 판단**, vary the number of emotional memories or the weight of the previous state. **쉴 때의 정서** controls how long positive feelings last during rest.
- **To see whether an exception survives a shared summary**, run `python memory_lab.py consolidate --copy-to ../baby-cold-test --ids ID1 ID2` with 2–7 related archived IDs. This uses the model to replace those records in the copy. If the input exceeds the limit, sources overlap, or summarization fails, the original records stay in place.

</details>

### Creating, Restoring, and Sharing State Snapshots

Before starting Baby, select **기억 → 실험 상태 백업·복원 → 전체 ZIP 백업** to save the memories and state on this computer. If Baby is running, click **종료** to quit and reopen the app.

**Did Baby retrieve the correction from episodic memory?** Right after a correction, the previous decision still contains your message. Have one more exchange on a different topic. Use a snapshot taken just before the test question as the starting point for both runs.

1. **Ask with memories intact.** Turn off screen observation so Baby cannot read the answer on your screen. Start Baby, ask the question, and check the answer and **활동 보기 → 추론 1**. Before quitting, select **기억 → 기억 다운로드 → 텍스트 파일 다운로드**. With default logging, the file includes the current memories and the exact requests sent to the model.
2. **Clear only episodic and archived memories.** Quit, reopen the app, and select the same ZIP. Choose **실험 상태(활동 기록 유지) → 선택 범위 복원** to restore the starting state and keep the local activity logs. Then select **사건·장기 기억 → 선택 범위 초기화**. Check that screen observation is off and repeat the question using the same model.

**Before comparing answers, check how the correction reached the model.** In each run, check **사건 기억·일기·메모** (memories, diary entries and notes), **최근 대화 보기** (recent exchanges) and **시작할 때 보낸 수첩과 단서** (notepad and prior cues) under **추론 1**. If Baby searches again or reads a diary, check the next model call, too.

- If the model never received the original episode in the first run, the two answers tell you little about its effect.
- If the correction also appears in recent conversation, repeat both runs from the same ZIP. After restoring the snapshot and applying any reset, select just the exchange with the correction under **첫 질문에서 최근 대화 제외** on the start screen. Check the notepad and the previous decision for the same clue.
  - This skips the exchange in recent conversation during autonomous activity before the first question and for all calls on that question. The next question uses the usual history. To clear the saved conversation, use **최근 대화 → 선택 범위 초기화**.

**What the snapshot restores and what to keep separately**

Choose a scope, open the backup ZIP, and select **선택 범위 복원**. For example, restoring **자작 도구·서랍 순서** from a ZIP that contains only the drawer order deletes your current custom tool code. Review any items the app lists before choosing **지우고 복원** or canceling. **선택 범위 초기화** clears the selected data without reading the ZIP.

- **To move the working files as well**, select **저장 상태 + 놀이방 작업 파일**. This also replaces supported source files you put there. Subfolders and unsupported files stay in place. Select **놀이방 작업 파일** to restore only those files.
- **저장 상태 전체** and **실험 상태(활동 기록 유지)** preserve current working files and cookies. Playroom usage and Baby’s chosen thought interval return with **몸 상태·직전 판단**.
- **Baby 웹 쿠키** requires a separate opt-in at backup and a separate selection at restore. Restoring an empty cookie list from before the first visit clears the current cookies. Keep archives containing cookies private. Web access is controlled independently of the backup.
- **자작 도구·서랍 순서** covers custom tools and drawer order, stored together in `custom_tools.json` in the runtime folder. Both **저장 상태 전체** and **실험 상태(활동 기록 유지)** include them. You can restore them separately from **기억 전체**. Resetting this scope removes custom tools and Baby’s arrangement. The **서랍 순서 뒤집기** experiment setting stays in effect. Saving and restoring code never runs it.
- Restoring **저장 상태 전체** also rolls the activity logs back to the snapshot. **기억 전체** covers episodic, archived and emotional memories, the fact notepad, recent conversation, diaries and free-form notes. It keeps the current body state, previous decision and experiment settings. Memories can form again during the run.
- Activity logs are observation records. Experiment settings include change history. Runtime state includes mood, the previous prediction, and pending writes. Open **상태 → 정서 변화 보기** to inspect valence and mood in the order they were recorded.
  - The horizontal axis shows the order of the records. The time between them can vary. The vertical axis runs from −1 (unpleasant) to +1 (pleasant). Pick a point where the lines diverge. Select **활동 보기** to jump to the step (**추론 2 직후** for step 2) or its tool result (**도구 처리 후**) if the entry is still in the activity panel.
- ZIP files can contain private conversations and screen contents. Keep models, application code, and exported text dumps separately. Restore one item at a time from an older memory ZIP. If the selected scope is unavailable, choose one of the items listed in the message and retry with the same ZIP.

* When moving memories to another machine, **use the same embedding model and revision**. Before downloading the model, set `EMBEDDING_MODEL_REVISION` in the new machine's `config.py` to the revision shown in the original startup log.

## Project Notes & Attributions

* **AI-Assisted Prototyping:** As reflected in the early commit history, this project began through rapid prototyping with Gemini and ChatGPT. Generative AI helped shape the early ideas, while the final architecture and code were repeatedly refactored and revised by hand.
* **Thanks for Foundational Work:** This project was deeply inspired by cognitive science, developmental psychology, control engineering, and many communicators who made those fields easier to understand through educational videos. Although this repository does not yet provide strict academic citations, I sincerely respect and thank everyone whose work made this project possible.
