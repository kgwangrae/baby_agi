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

* Future design ideas and the architecture roadmap are documented in [TODO.md](TODO.md).
* This project implements a tiny digital lifeform inside a MacBook that interacts with its user, mirroring the curiosity, emotional volatility, and learning patterns of a toddler.
* `Baby` spoke its very first words to Dad on May 19, 2026.
* **Tip:** Use the [local app](#run) to follow Baby’s thoughts, emotions, and sleep while you chat.

*AI-translated from the [Korean original](README_ko.md).*

## 0. The Core Project Manifesto

* **AI Evolution Should Be Accessible to All**
The explosive evolution of AI is an inevitable reality already unfolding in front of us. In the midst of this massive shift, the value we must protect most is that the benefits of this technology should never be monopolized by a small privileged class. Rich or not, everyone should be able to reliably and equally enjoy the abundance and convenience created by AI progress. This project is built to run on a normal consumer MacBook (MBP M4 Pro with 24GB RAM), as a practical demonstration that this kind of universal intelligence can be made feasible.

* **Free Thought, Safe Action**: `The Playpen Architecture`
Legacy approaches that force intelligent agents into rigid predefined constraints choke off the agent's real potential. More importantly, static boundaries can never structurally keep up with social norms that change across time and culture. Just as we do not police a teenager's thoughts but temporarily withhold physical privileges such as driving, legal authority, or voting until they are ready, this project proposes a different framework for intelligent agents: allow full freedom of thought through inner monologue, while safely managing only the physical tool-execution layer that could accidentally harm the system. This **Playpen Architecture**, where thought is free but action is protected, together with the **Conscience Loop**, where the agent applies its own brake right before tool execution, forms a sturdy foundation for safer and more ethical AI agents.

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
* **Level 4 (Frozen reasoning model)** receives experiences and states as inputs. Baby can switch models with the device or screen setting. Experience does not retrain their weights.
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

The key to nurturing a growing intelligence is not suppressing the size of its reason or emotion. It needs a warm but firm boundary that lets it learn and adapt safely. This is similar to how we protect teenagers by temporarily limiting driving or independent legal authority until they are ready.

* **Restricted Body (Blocking Arbitrary Code Execution):**
Baby can only move inside a virtual digital playpen. Instead of executing raw Python `eval()` calls that could damage the system, it uses a safe math parser (`SafeMathEvaluator`) that inspects code structure step by step. This creates a hard physical constraint that prevents Baby from accessing arbitrary local files through `os` or changing system settings through `sys`.

* **One-Way Visual Isolation (Separating Eyes from Hands):**
The visual engine can look at Dad's current monitor and summarize it, but it has no permission to click the mouse or type on the keyboard. If Baby sees something on the screen and wants to change something on the computer, it must politely ask Dad in text or go through a strictly guarded tool interface.

* **The “conscience loop” before a write.** When Baby proposes writing to the fact notepad or creating, editing or discarding a free-form note during conversation, the engine estimates how considering that action would shift the current emotional state. A large shift classified as fear can block the write. Calculations and diary tools are exempt from this check. Sleep and available energy impose separate limits.
  * “How does this thought feel now?” and “How will the result feel?” are separate questions. The model’s forecast is reserved for evaluating the returned outcome. It has no vote in this check.

* **No Web Search by Default (Noise Isolation):**
Baby is still highly plastic. Raw spam, random noise, or hostile text from the web could easily contaminate its memory space. The playpen is therefore initially limited to the local MacBook.

## 6. Modular Interaction (`Token-Mediated Interpretability`) and Local Model Selection

Directly blending unknown neural weights or attempting complex geometric synchronization makes compute explode and makes the system harder to inspect. This project instead makes modules communicate through human-readable tokens and selects models that make the most of Apple Silicon local execution.

The underlying claim is simple: language itself can be treated as a human-facing latent space. Just as different color codes (`0xf00`, `0xf44`) can both be understood as “red,” token-mediated coordination gives separate modules a shared coordinate system that remains interpretable to humans.

* **Non-Invasive Interaction:** The emotion engine never directly touches the reasoning model's weights. It communicates through clear linguistic tokens that humans can understand.
* **Readable state.** For example, `FEAR (STARTLED)` is a label assigned by the emotion engine. If Baby seems reluctant to write, check the activity log to see whether it proposed the write and whether the program stopped it.
* **Local inference costs:** Passing memories and body state as text lets Baby use new experiences without retraining the model. Longer inputs and repeated calls still increase response time.


### Model selection by device and screen observation

**Reasoning** uses Qwen2.5 Instruct Q4_K_M by default. At startup and whenever you toggle screen observation, Baby chooses the largest installed local Ollama model up to the size below. Select the model beside the chat heading to see the current choice and what would change with screen observation.

| Example device | Observation on | Off |
|---|---:|---:|
| MacBook Pro 24 GB or RTX 5070 12 GB | 7B | 14B |
| Mac 32 GB | 14B | 14B |
| Mac Studio 36 GB or RTX 5090 32 GB | 14B | 32B |
| Mac Studio 48 GB or more | 32B | 32B |

- **First run** — Start Ollama and open **상태 → 추론 모델 선택 → 추론 모델 준비** to download missing defaults. If you installed them separately with `python prepare_models.py reasoning` while automatic selection was active, select **설치 확인 후 적용** or enter `/모델 확인`.
- **Switch models** — Under **화면 관찰**, choose **켤 때** (on) or **끌 때** (off), pick a model, and select **적용**. Baby applies the choice at startup or after the current task finishes and saves it in `runtime_state.json` in the working directory. Select **기본** to reset just that setting. If you set `AGI_OLLAMA_MODEL`, it becomes the default. A separate inference server uses your explicit choice or 7B.
- **Compare observation on and off** — Keep the model the same for both settings. Open **활동 보기** to check which model Baby actually requested. If a model is missing or Baby cannot verify it supports local chat, the chat header shows why Baby reverted to the default. Turning off observation releases the vision model. Other clients sharing Ollama may need to reload a previous reasoning model.

<details>
<summary>Slow or empty responses</summary>

- [Presets](model_profiles.py) use Apple unified memory or the memory of one NVIDIA GPU. Unknown devices default to 7B. Apple Silicon and NVIDIA users can choose from the same list with observation on or off, including larger models. Select **다운로드 후 적용** to review the model and download size before confirming.
- For example, Qwen2.5 32B (about 19.9 GB) may use system RAM on an RTX 5070 with 12 GB of VRAM, slowing responses. A MacBook Pro with 24 GB of unified memory may run out of space when the vision model is also loaded. File size and runtime memory use differ. Compare **실험 → 모델 입력과 대기** with the `model_runtime` entry in the activity log.
- Other models may produce invalid JSON for tool calls or spend the generation budget on a thinking trace before returning an answer. Baby requests that models disable separate thinking output when supported. The [EXAONE 3.5 license](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct/blob/main/LICENSE) limits use to noncommercial research.

</details>

<details>
<summary>Try a downloaded GGUF or Safetensors model</summary>

Open **상태 → 추론 모델 선택** and choose whether the model applies when screen observation is on (**켤 때**) or off (**끌 때**). Select an installed model from the list, or choose **새 모델 등록… → 모델 등록…**. Use a chat model that can respond in JSON.

- **GGUF 파일 선택** accepts multiple models at once. For a [split model](https://github.com/ollama/ollama/blob/main/docs/import.mdx), select all shards of the same quantization with their original filenames.
- **Safetensors 폴더** takes one model directory containing `model.safetensors` or its shards, `config.json` and a tokenizer. Expand **등록 파일** to review which files will be sent. Baby skips subdirectories. Check that [Ollama](https://docs.ollama.com/import) supports the model.

Check names and temporary disk space, then keep the tab open until the import finishes. **A single model** is applied after import. **For multiple models**, Baby imports eligible entries in sequence and keeps your current selection. Apply the model you want from the list. You can retry failed entries without repeating successful imports.

The switch takes effect after the current task. Check the model requested for each step under **활동 보기**. If replies look garbled, try a short greeting in a fresh Ollama chat and compare each original file’s SHA-256 with the publisher’s checksum. **삭제** removes only the confirmed tag from local Ollama. Your source files and memories stay intact.

**The model applies only to the screen observation state you chose. Baby saves the choice once it starts.** If memory is tight, apply the **기본** entry to restore the default selection policy. The model stays installed in local Ollama. If Baby can’t determine the size of a model it used, it asks Ollama to unload it on exit.

</details>

* **Visual Observer (`Qwen2-VL-7B-Instruct-4bit`):**
This is Baby's "eyes," summarizing Dad's current work screen clearly. It uses Apple Silicon's MLX acceleration runtime efficiently, so passing screen captures into the model produces little overhead and does not noticeably slow the MacBook down.
* **Emotional Embedding (`paraphrase-multilingual-MiniLM-L12-v2`):**
This very small embedding model connects subtle Korean-English semantic nuance while using almost no computer resources. It enables fast vector database (`ChromaDB`) distance operations, recreating the uniquely human emotional shortcut: judging very quickly by intuition even when the rational evidence is still incomplete.

## 7. Execution & Maintenance

This project is optimized for Apple Silicon. An initial Windows (NVIDIA GPU) port is also available. It has also been run on Windows with an NVIDIA GPU; see [Windows (NVIDIA GPU)](#windows-nvidia-gpu) below for that setup.

### ⚠️ Before You Run

1. **Names and relationships:** A new notepad starts empty. Introduce yourself and see how Baby addresses you later. After you restore old notes or memories, Baby may use names recorded in them.
2. **Hardware and Disk Space:** By default, this project runs three models in local memory: the reasoning core, the visual VLM, and the emotional embedding model. Since a high-performance multimodal vision-language model must also be downloaded, it requires **substantial free disk space**.
3. **Screen Capture Permission and Local Privacy:** Baby uses screen-capture permission to watch Dad's work. By default, screen images, conversations, and memories are processed locally.
   * If `AGI_OLLAMA_CHAT_URL` points to an external server, reasoning inputs are sent to that server.

### Environment Setup

The environment uses Python 3.14.

#### macOS (Apple Silicon)

* **Install and Run Ollama:** Download and run the macOS app from the [official Ollama website](https://ollama.com).
* **Prepare a Conda Python Environment:** Build the environment from `environment.yml`.
  * On MacBook, **miniforge is recommended**. ([Installer](https://conda-forge.org/download/))
* **Screen capture permission:** Allow screen recording for your terminal or IDE in System Settings → Privacy & Security → Screen & System Audio Recording.

```sh
# (If needed) Install Miniforge optimized for Apple Silicon
brew install miniforge

# Create and activate the environment (use update instead of create for an existing environment)
conda env create -f environment.yml
conda activate baby_agi

# Pull the local reasoning model
python prepare_models.py reasoning
```

#### Windows (NVIDIA GPU)

The initial port was verified on Windows 11 with an RTX 5070 (12 GB VRAM). With the reasoning core and the vision model both loaded, 12 GB of VRAM is almost fully used, so there is little room for other GPU workloads at the same time.

* **Install Ollama and Miniforge:** Download the Windows installers for [Ollama](https://ollama.com) and [Miniforge](https://conda-forge.org/download/), or install both with `winget` as shown below. Then launch Ollama.
  * Open a new PowerShell window for the environment creation commands.
* **Use the Windows environment file:** Build the environment from **`environment_windows.yml`** instead of `environment.yml`. It includes the CUDA build of MLX (`mlx-cuda-13`) and Windows OCR (`winocr`).
  * Use an NVIDIA driver that supports CUDA 13 (R580 or newer).

```powershell
# (If needed) Install Ollama and Miniforge
winget install Ollama.Ollama
winget install CondaForge.Miniforge3

# Create and activate the Windows environment (use update instead of create for an existing environment)
conda env create -f environment_windows.yml
conda activate baby_agi

# Pull the local reasoning model
python prepare_models.py reasoning
```

<details>
<summary>Windows setup or screen observation issues</summary>

* **Conda:** If PowerShell cannot find `conda`, run `conda init powershell` from Miniforge Prompt and reopen PowerShell.
  * On your own PC, if script execution is blocked, use `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
* **CUDA or cuDNN DLL errors:** In the PowerShell window with Baby's environment activated, set these paths first, then restart Baby.
  * This applies only to the current window.

```powershell
$nv = "$env:CONDA_PREFIX\Lib\site-packages\nvidia"
$env:PATH = "$nv\cudnn\bin;$nv\cu13\bin\x86_64;$env:PATH"
```

* **OCR (text recognition):** If the vision model fails, Baby uses installed Korean OCR, falling back to English if installed.
  * Install the required language feature in Settings → Time & language → Language & region.

</details>

### ⚠️ First-Time Boot Note (Vision and Embedding Model Downloads)

Open the app and choose **상태 → 모델 파일 → 임베딩 준비** before starting Baby. For scene descriptions in addition to text recognition, use **시각 모델 준비** to download Qwen2-VL. To fetch both models from a terminal, run

```sh
python prepare_models.py
```

* At runtime, Baby uses only the local cache for these models. To download just one model, run `python prepare_models.py embedding` or `python prepare_models.py vision`.
  * Choose **OCR만 사용** to skip loading the vision model. Screen observation permission is separate. In the status panel, `[OCR fallback]` in the last screen summary means text recognition is being used instead of the vision model.

### Start from the Sample State Snapshot

Teaching forms of address and interaction patterns from scratch can take more effort than expected. A sample snapshot with relatively stable interaction is provided so you can start faster.

Back up the current state first. Before starting Baby, open **기억 → 실험 상태 백업·복원**, select the Korean sample archive `demo_state_snapshot_ko.zip`, and restore episodic and archived memories, emotional memories, or the notepad one at a time. This sample omits recent conversation and experiment settings.

### 🛌 Talking to Baby and Putting It to Sleep

* When teaching Baby something, repeat it several times and kindly explain in the chat window which method is better.
* Fatigue and arousal control automatic sleep; rest allows Baby to recover and wake. Use `/status` to inspect sleep state, screen observation, fatigue, and thought readiness separately.
  * **Manual sleep:** `/자자`, `/잘자`, `/sleep`, or `/go to sleep` pauses screen capture and spontaneous tool use. Baby stays asleep until `/일어나`, `/wake`, or `/wake up`. You can still talk during sleep.
  * **Screen observation only:** `/eyes off` or `/화면 끄기` pauses observation while keeping awake conversation available. Use `/eyes on` or `/화면 켜기` to allow observation again. This choice persists across restarts and waking. The vision model loads when Baby first interprets a screen image. Turning observation off unloads it. Sleep alone pauses capture and keeps the model loaded.
  * **Actions near waking:** During automatic sleep, the calculator is available when thought readiness is high enough. Dream requests to write files or facts are not executed; the reason is shown. Requests are never queued for automatic execution after waking.
  * **Note:** Without the slash (`/`), phrases such as “자자” or “잘자” are ordinary conversation.
* The status panel shows the last real conversation separately from transient dreams and recall. Fatigue and arousal should continue falling during quiet stretches without dreams.

### Demo Logs

Short execution examples are available in [`demo/ko`](demo/ko/). Currently, it is only available in Korean.

- In the demo, Baby initially says Dad lives in "Seoul" based on old memory.
- It soon accepts the new information that Dad is now in London, and after several rounds of trial and error, learns the condition: "greet Dad in Korean, but greet other people in English."
- By the end, it maintains the rule that Dad should be greeted in Korean even when Dad speaks in English, and it also shows spontaneous idle responses.
- The included runtime debug captures show how Baby's emotional state, arousal, valence, mood, RPE, recent chat, and inner monologue update during the process.

### Run

**Local app** · Set up the environment and models above and start Ollama. Double-click `Baby.command` on macOS or `Baby.cmd` on Windows. You can also run `conda activate baby_agi` and then `python app.py` from the project folder. If your browser does not open, use the address in the launcher window. Keep it private. It grants access to the conversation and memories.

- Review the last saved state and memories before starting. Check the screen observation setting, then select **Baby 시작하기**. Observation defaults to off when there is no saved preference. The app itself may appear in captures.
- In **상태** (state), control sleep and screen observation independently. **기억** (memory) shows episodic, archived and emotional memories, the fact notepad and free-form notes. **활동 기록** (activity) shows retrieved memories and tool results for each reasoning step. On narrow screens, select **상태와 기록**.
- While you wait, select **활동 보기** (view activity). The app shows which call is running. At each step, Baby first gives a brief reason in **속생각** (thought), even when replying or staying quiet. If the reason is missing or comes after the action, the app stops before carrying out that step. Expand a step to see the previous and new predictions and elapsed time. Select **상태 변화 보기** to compare emotions, fatigue, and reported burden before and after the step. Longer records open in a larger view. If screen observation is on, Baby may see those records on the next turn.
- Choose **실험 → 수면 → 5배 → 변경 적용** to speed up sleep. Fatigue subsides faster and opportunities to dream or organize memories come sooner. Model calls still take real time and memory dates stay on the calendar. If you put Baby to sleep manually, wake Baby manually too.
  - You can also adjust the cost of looking for a cue for a dream or spontaneous recall, or the threshold for updating emotional memory. Change one setting at a time. In **활동 보기**, check what Baby retrieved, how far the prediction missed, and whether emotional memory changed.
  - Changes take effect between tasks. The settings and the last 50 changes are saved in `runtime_state.json` and carry over to the next run. Restoring defaults keeps the memories Baby has formed.
- Under **실험 → 사고와 피로**, set separate intervals for spontaneous thoughts while awake (120 seconds by default) and dreams (240 seconds). Shorter intervals give Baby more chances to think. With screen observation on, a shorter waking interval also means more screen reads. A previously saved custom interval now applies only while awake.
- Under **실험 → 교류 선호도**, choose a value from −1 (prefers time alone) to +1 (prefers company), then click **변경 적용**. This trait stays fixed regardless of time or the number of exchanges.
  - The default **−0.2** indicates a slight preference for time alone. **0** is neutral. Uncheck **추론에 교류 선호도 전달** to omit both the value and the scale. Expand a step in **활동 보기** to see the setting and whether the prompt included it.
  - **추론에 대화창 상태 전달** is on by default. Even with screen observation off, an awake Baby can tell at each step whether the chat window has focus or there was recent typing. **활동 보기** shows the cue sent to the model. The cue contains no draft text. If you enable screen observation separately, a screenshot may include a visible draft.
- **What did Baby carry forward?** Conversations, screen changes, spontaneous recall, and dreams use the same decision process. Open any step in **활동 보기** to see how many exchanges went into that request. **이전 활동 보기** shows what carried over from earlier activities. **앞선 단계 보기** shows each earlier thought alongside the words Baby sent, the tool input and result, or the memory lookup from that step.
  - Each decision includes the current time and the time of the original input, even when the preference is hidden. Recent conversations show when each message arrived and when Baby replied. Earlier steps show when Baby spoke, thought, received a tool result or looked up a memory. Grouped replies and repeated steps show the first and last times.
  - **실행 완료** means the tool returned a result. Check whether it meets the request. Consecutive steps with identical visible content appear together, for example as “추론 1~3”. Each execution still has its own record.
  - **Baby can keep thinking after speaking.** Follow-up steps use the time and calls left in the same task. Replies to one message share a single entry in `recent_context.json`, which keeps up to eight exchanges (200 characters per field). **최근 대화 보기** still shows the conversation sent before that reply. Speech in dreams stays out of the chat.
  - In **실험 → 최근 생각**, choose how many steps to share across the current task and earlier activities. The default is eight steps, with up to 500 characters per thought. Earlier activities expire 300 seconds after they end or when the session ends. Set the time to 0 to use the step limit alone. Set the step limit to 0 to omit earlier thoughts and activities while keeping recent exchanges, the current input, words already sent and tool results from this task, and the latest memory lookup.
  - **If you send a message mid-task**, Baby waits for the current call to return and starts the new message at call 1. Fatigue and actual results carry over. An unsent reply stays briefly in recent activity. Baby can use it, change it or move on.
- Under **실험 → 한 작업의 추론 한도**, set the maximum number of calls per turn, the time budget, and the output token limit per call. Baby can only wrap up on the last call, so it needs at least two calls to use a calculator and answer based on the result.
- To compare long inputs or larger models, open **실험 → 모델 입력과 대기** to adjust the context limit and response timeouts. Reasoning and memory compression each default to a five-minute timeout, adjustable up to ten minutes. Reasoning also stops at the remaining time limit for the task. A context limit of 0 uses Ollama's setting. Keep the starting state and model fixed, change one setting at a time, and compare processed input and timeouts. Expand a step in **활동 보기** to see cached input tokens, input processing time and generation time when the server reports them.
- To see where an answer might have come from, open **활동 보기 → 추론 1 → 시작할 때 보낸 수첩과 단서**. Check whether the answer was already in the fact notepad or the previous decision.
  - Under **추론 입력**, **사건 기억(단기)** and **장기 보관 기억** distinguish where each episode was stored at retrieval time. **정서 판단** lists the emotional memories used to estimate the reaction.
- Open **활동 보기 → 기억 정리** to see which candidates Baby archived and how many records it deleted. For combined episodes, the entry includes the source IDs and an excerpt from the saved summary.
- Under **기억 → 자유 메모**, see what Baby writes, groups or discards. Only the text is required. Baby can add or change titles and group names later. It can search notes and dated diary entries together by keyword. Only requested records appear in the context.
  - Discarded notes disappear from Baby’s searches but remain visible here and in ZIP backups. Use **전체 ZIP 백업** to keep the full diary and notes. Diagnostic text exports may include what Baby read or wrote through tools.
- To see what Baby chooses to save in the **fact notepad**, use ordinary conversation, even for names and birthdays. Check **활동 보기** for the request and its outcome. Enter `/facts` to see the current entries.
  - To edit the notepad yourself, enter a single line such as `/facts set Baby name = Robin` while Baby is awake and has enough energy. This overwrites any existing value for that key and skips the model call. The conversation history records which entry you edited without copying the value.
- **작업 중단** stops further work at the next available checkpoint. An ongoing call may finish and previous writes remain in effect. Closing the tab leaves Baby running. Select **종료** and wait for the process to finish.
  - Across restarts, Baby skips an identical change to the fact notepad, diary or notes if it succeeded or may have taken effect in an unfinished task. The restriction lifts when Baby finishes the task. If the outcome is uncertain, check the affected record before asking again.
- The app saves its state in the current working folder. Only excerpts of recent conversations carry over on restart. **활동 보기** shows recent events from this run.

<details>
<summary>Review a past run or export memories</summary>

Technical errors go to `technical_logs/baby.log`. Baby keeps up to three previous files, about 2 MiB each. Review error messages and file paths before sharing.

The app writes a JSONL trace for each run under `activity_logs/`. **Even a summary can contain private conversations, screen descriptions, and memories.** Check before sharing. To remove an old trace, close Baby and delete that run’s folder.

| What you need | Setting before launch |
|---|---|
| Requests sent to the model and responses returned | `AGI_ACTIVITY_LOG=detail` (default) |
| Memory IDs and call counts | `AGI_ACTIVITY_LOG=summary` omits raw requests, responses, and repeated context |
| No trace files | `AGI_ACTIVITY_LOG=off` |

- Under **기억 → 기억 다운로드**, download the three memory collections, fact notepad, saved state, and the latest saved run’s model requests, responses, and tool records in one text file. The opening summary identifies the code version and included records. Baby keeps a copy in `debug_dumps/`.
  - The trace includes requested context limits and timeouts, plus token counts reported in the response. For each model and context-setting combination, `model_runtime` samples the local Ollama server's loaded state after the first response. It does not prove that the model processed every part of the submitted text.
- Under **시작 전 → 기억 → 한자가 포함된 기억 삭제**, removal deletes each entry containing unsupported ideographs in full. Review the list and back up anything you need first.

</details>

### Can Baby learn a new rule and still read last month’s ledger?

Suppose Garam switched from thousands of won to won in December. Ask **“November and December both show 17. How many won does each entry represent?”** To get both right, Baby needs to remember when the old rule applied.

1. Once the old rule appears in **기억 → 장기 보관 기억** (archived memories), close Baby. From its state folder, make two copies with the same starting memories and settings. In each new folder, run the command printed for that copy.

   ```sh
   python memory_lab.py copy --copy-to ../baby-a
   python memory_lab.py copy --copy-to ../baby-b
   ```

2. Under **실험 → 기억 정리 → 장기기억 재정리 기준 간격(초)**, set the interval to 0 in one copy and 1,800 in the other. Apply the changes. Give both the same correction, using the same model and sleep speed. **Zero stops future reviews and keeps existing interpretations.** The default of 1,800 seconds sets the mean interval between opportunities during idle time.
3. Open **활동 보기 → 장기기억 재정리** to see which interpretation changed. If the ledger memory stayed the same, the comparison cannot yet tell you what revising it does.
4. Once the correction drops out of recent conversation, ask both copies the same question. An answer in the notepad makes it harder to tell which clue helped. If both get **17,000 won for November and 17 won for December**, compare whether they looked up the original and how many calls and how much time they needed.

A review can change what Baby normally recalls while preserving the archived record and its retrieval vector. Compare the two under **장기 보관 기억 → 현재의 회상 표현**. When Baby asks a follow-up question in its own words, it sees the current interpretation alongside the earlier record, which may be excerpted. A direct ID lookup returns the archived text with the current interpretation listed separately. If the record was already a summary when archived, that summary is as far back as the lookup goes.

<details>
<summary>If retrieval missed the correction, test excerpts and summaries separately</summary>

New episodes and long queries are split to fit the embedding model. Baby weights the resulting vectors by the number of content tokens in each piece, then rescales their average. This gives each episode **one vector and one place in the candidate list**. A brief exception may still get lost among unrelated details.

**Existing vectors stay as they are.** To compare methods, close Baby and work from its state folder.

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

- Restoring **모두** also rolls the activity logs back to the snapshot. **기억 전체** covers episodic, archived and emotional memories, the fact notepad, recent conversation, diaries and free-form notes. It keeps the current body state, previous decision and experiment settings. Memories can form again during the run.
- Activity logs are observation records. Experiment settings include change history. Runtime state includes mood, the previous prediction, and pending writes. Open **상태 → 정서 변화 보기** to inspect valence and mood in the order they were recorded.
  - Pick a point where valence and mood diverge. Select **활동 보기** to jump to the corresponding task if it is still in the activity panel.
- ZIP files can contain private conversations and screen contents. Keep models, application code, and exported text dumps separately. Older memory ZIPs support restoring individual components present in the archive.

* When moving memories to another machine, **use the same embedding model and revision**. Before downloading the model, set `EMBEDDING_MODEL_REVISION` in the new machine's `config.py` to the revision shown in the original startup log.

## Project Notes & Attributions

* **AI-Assisted Prototyping:** As reflected in the early commit history, this project began through rapid prototyping with Gemini and ChatGPT. Generative AI helped shape the early ideas, while the final architecture and code were repeatedly refactored and revised by hand.
* **Thanks for Foundational Work:** This project was deeply inspired by cognitive science, developmental psychology, control engineering, and many communicators who made those fields easier to understand through educational videos. Although this repository does not yet provide strict academic citations, I sincerely respect and thank everyone whose work made this project possible.
