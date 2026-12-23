<div align="center">

<img src="./docs/product/assets/diffusorrt-logo.png" width="288" alt="">
<h1>DiffusorRT</h1>
<h3>Diffusion language models. Local hardware. One runtime.</h3>

<p>
<a href="#news"><strong>News</strong></a> &nbsp;·&nbsp;
<a href="#highlights"><strong>Highlights</strong></a> &nbsp;·&nbsp;
<a href="#downloads">Downloads</a> &nbsp;·&nbsp;
<a href="#supported-models-and-platforms">Platforms</a> &nbsp;·&nbsp;
<a href="#research">Research</a> &nbsp;·&nbsp;
<a href="./INDEX.md">Docs</a>
</p>

<p><strong><a href="https://apps.apple.com/app/id6839914398">iPhone: Free on the App&nbsp;Store</a></strong> &nbsp;·&nbsp; <a name="mobile-beta"></a><a href="mailto:yli758@wisc.edu?subject=Diffusor%20Android%20beta">Android beta</a></p>

<img src="./docs/product/assets/diffusorrt-mac-iphone.png" width="100%" alt="The native Mac GUI fills in Python code with block diffusion. On iPhone, DFlash (CrossInfer) drafts and verifies a reply about attention.">

<table align="center" width="100%">
<tr>
<td align="center" width="340"><strong>M4 Max</strong><br><a href="#research"><strong>408.7&nbsp;tok/s</strong></a><br><sub>2.73× vs AR · Python</sub></td>
<td align="center" width="340"><strong>iPhone</strong><br><a href="#research"><strong>30.1&nbsp;tok/s</strong></a><br><sub>2.25× vs AR · Math</sub></td>
<td align="center" width="340"><strong>First text</strong><br><a href="#research"><strong>296&nbsp;ms</strong></a><br><sub>iPhone · Chinese</sub></td>
</tr>
</table>

<p><sub><strong>DFlash · Qwen3.5-4B Q4</strong> &nbsp;·&nbsp; Mac engine decode and warm iPhone 15 Pro app timings. <a href="#research">See the benchmarks →</a></sub></p>

<p>
<strong>Metal</strong>&nbsp;·&nbsp;<a href="#mac-gui">Mac&nbsp;GUI</a>&nbsp;&amp;&nbsp;<a href="./iphone/README.md">iPhone&nbsp;App</a> &emsp;
<strong>Hexagon</strong>&nbsp;·&nbsp;<a href="#mobile-beta">Android</a> &emsp;
<strong>CUDA</strong>&nbsp;·&nbsp;<a href="./windows/README.md">Windows</a>&nbsp;&amp;&nbsp;<a href="#linux-cuda">Linux</a>
</p>

<sub>A <a href="https://jimmy-yilong-li.github.io/NoBlackBoxes/"><strong>NoBlackBoxes</strong></a> Project by <a href="https://jimmy-yilong-li.github.io/">Yilong Li</a></sub>

</div>

## News

**2026-12-22 &nbsp;·&nbsp; Diffusor 1.4 for iPhone is now available for free on the [App Store](https://apps.apple.com/app/id6839914398).**
Ask about a photo, polish a draft, or chat with your meeting notes. The models run on your iPhone.

**2026-12-14 &nbsp;·&nbsp; [Diffusor 1.4 for iPhone](./iphone/README.md) entered device testing.**
The direct Metal test build runs without MLX or llama.cpp. CrossInfer pairs our Metal engine with a Core ML drafter on the Apple Neural Engine.

**2026-12-13 &nbsp;·&nbsp; More models on native Metal.**
On Mac, Nemotron-3B now runs diffusion, self-speculation and autoregressive decoding from one checkpoint. Dream-7B, Dream-Coder-7B and LLaDA-8B generated replies through the native API. Qwen3.5-4B also answered photo questions.

**2026-12-13 &nbsp;·&nbsp; Fewer GPU launches for diffusion.**
Grouping 4-bit projections reduced GPU launches per layer from seven to four. On a Fibonacci coding prompt, median generation time on M4 Max fell **10% for MDLM** and **8% for BD3LM**.

**2026-12-13 &nbsp;·&nbsp; One GPU wait per DFlash round.**
For greedy text generation, the GPU passes draft tokens straight to verification. On M4 Max, four Qwen3.5-4B prompts finished **1.9–2.9%** sooner with identical output.

**2026-12-03 &nbsp;·&nbsp; [Native Metal on Mac](#mac-runtime).**
The native preview runs Qwen3.5-4B through our Metal engine in the CLI and both Mac windows. The [public SDK](#install) uses MLX.

**2026-11-29 &nbsp;·&nbsp; [Resumable downloads on Android](#mobile-beta).**
The Snapdragon preview can resume interrupted model downloads, check device compatibility and remove installed packs. Inference runs on the Hexagon NPU.

<details>
<summary>Earlier milestones · Mobile inference and SDK releases</summary>

**2026-11-29 · [Cross-accelerator DFlash on iPhone](./iphone/README.md#measured-on-iphone-15-pro).** The Neural Engine drafts and the GPU verifies. On iPhone 15 Pro, CrossInfer cut a 64-token arithmetic reply from 4.78 to 2.43 seconds.

**2026-11-21 · [First Metal DFlash demo](./DFlash/README.md#on-device-results).** A diffusion drafter and a 4-bit target ran together on the iPhone GPU. The [Mac runtime](#mac-runtime) and iPhone app share a native decoding core; the [Mac GUI](#mac-gui) also gained a per-message mode picker.

**2026-11-20 · AMD Radeon.** Nemotron-3B self-speculative decoding also ran end to end on the Radeon 8060S using ROCm. The ROCm and Windows CUDA providers are not public downloads.

| Date | Public releases |
|---|---|
| **2026-11-13** | **SDK source published.** The Apache-2.0 SDK includes the Mac and Windows chat interfaces and matches the 0.2.6 wheel. [Install from source](#install-from-source). |
| **2026-11-12** | **[SDK 0.2.6: local chat and visible diffusion](https://github.com/jimmy-yilong-li/DiffusorRT/releases/tag/v0.2.6).** Open the Mac chat window, stop a supported reply, or replay its masked-token canvas. [Mac guide](./mac/README.md) · [Windows interface preview](./windows/README.md). |
| **2026-11-02** | **[SDK 0.2.5](https://github.com/jimmy-yilong-li/DiffusorRT/releases/tag/v0.2.5).** Clearer deployment errors and upgrade checks. |

</details>

## Highlights

<a name="iphone-app"></a>

### Diffusor for iPhone

**Turn a meeting into a conversation.** Record a discussion, open its notes and ask *“What did we decide?”* Then draft a follow-up email and polish one sentence before sending it. Speech, photos and text are processed on the phone.

<p align="center">
<a href="./iphone/README.md"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/62/30/46/623046ef-bfda-be93-ae2b-33be06be49d5/01-ask-about-your-meeting.png/600x0w.jpg" width="25%" alt="Ask about decisions and action items in a saved meeting."></a>
<a href="./iphone/README.md"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource221/v4/04/7b/a9/047ba96c-1603-d296-3514-c71992ddf99d/02-chat-with-text.png/600x0w.jpg" width="25%" alt="Chat with a passage of text attached to a question."></a>
<a href="./iphone/README.md"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/c4/62/6a/c4626a8e-ba1e-03ee-9228-28aadbc2bbe4/03-model-settings.png/600x0w.jpg" width="25%" alt="Choose a model and adjust thinking and response length."></a>
</p>

| In the app | What you can do |
|---|---|
| **[Chat](./iphone/README.md)** | CrossInfer drafts on the Neural Engine. Qwen3.5-4B verifies each block in one GPU pass. Switch to Nemotron to compare diffusion, self-speculation and autoregressive decoding on the same weights. |
| **Photos** | Ask about a photo, then follow up on a detail without attaching the image again. |
| **Polish** | Select a phrase, choose a tone and review each suggested edit in place. Keep the words you like, or copy the original. |
| **Private Meeting** | Transcribe with Whisper and summarize locally. Tap **Chat to the Notes** to ask about decisions or action items without copying the transcript. |

The photo-capable Qwen3.5 model, its encoder and the CrossInfer drafter come with the app on supported iPhones. Download Whisper once for Private Meeting. [iPhone guide](./iphone/README.md) · [Model packs](#iphone-model-packs)

### Mac GUI

- **Watch a reply form.** In the native Mac preview, open **Get a Model**, choose a model and turn on **Live decode**. See BD3LM fill the current block, then replay the steps after it finishes.
- **Compare decoding modes.** With one Nemotron model, try the same prompt in diffusion, self-speculation and autoregressive mode. Inspect the answer, token rate and number of forward passes side by side with the conversation.
- **Try paired drafting.** With the [direct Metal preview](#mac-runtime), switch Qwen3.5-4B between autoregressive decoding and DFlash. Both the draft and verification run on the Mac GPU.

[SDK chat window](./mac/README.md#chat-window) · [Desktop gallery](#desktop-experience) · [Models and deployment](#supported-models-and-platforms)

## Research

### DFlash on Mac and iPhone

DFlash drafts a block of tokens in parallel. Qwen3.5-4B checks the block in one pass. The more tokens it accepts, the fewer passes it needs to finish a reply.

**Mac · M4 Max.** Our standalone Metal engine generated Python code at **408.7 tok/s**, up from **149.9 tok/s** with one-token-at-a-time autoregressive decoding (AR). Across six prompts, DFlash delivered **0.91× to 2.73×** the AR throughput. Four replies matched AR token for token, including the arithmetic answer at **374.3 tok/s**. The Python and Chinese replies differed.

Through the [installed runtime](#mac-runtime), DiffusorRT generated Python code at **140.7 tok/s** without drafting, about **1.4×** the [101.4 tok/s reported for llama.cpp](https://llamaperf.com/?engine=1&gpu=22&sort=fastest) on M4 Max with 4-bit Qwen3.5-4B. DFlash lifted throughput to **369.2 tok/s** (**2.62×**).

**iPhone 15 Pro.** Each mode returned the same 64-token arithmetic answer. The app clock starts when you tap Send, so the rates below include the wait for the first text.

| Qwen3.5-4B Q4 · warm | First text | Full reply | tok/s | vs AR |
|---|---:|---:|---:|---:|
| AR · GPU | 545 ms | 4.78 s | 13.4 | 1.00× |
| DFlash · GPU draft and verification | 531 ms | **2.13 s** | **30.1** | **2.25×** |
| CrossInfer · Neural Engine draft, GPU verification | 550 ms | **2.43 s** | **26.4** | **1.97×** |

The fastest observed time to first readable text (TTFT) was **296 ms** on a separate Chinese prompt. [Three warm prompts on iPhone 15 Pro](./iphone/README.md#measured-on-iphone-15-pro) · November 2026 Debug build, before 1.4.

### Linux CUDA

**What should stay on the accelerator while a diffusion model writes one reply?**
On an 8 GB RTX 4070 Laptop, a collaborator ran Nemotron-3B in three decoding modes
with the same weights. Scoring multi-row windows on the GPU moved block diffusion
from **44.0 to 50.2 tokens/s** on six prompts. Autoregressive decoding stayed at
**33.9 tokens/s**: a single row still took the host path.

On Apple Silicon, a real Qwen3-MDLM 0.6B request tells a different story:
**4.81 s of forward execution versus 0.53 s of selection** in a 5.35 s warm
request.

### Mac runtime

**One Nemotron-3B checkpoint, three decoding modes.** The C++ engine runs diffusion, autoregressive decoding and linear self-speculation on Metal. In the last mode, Nemotron drafts several tokens, then verifies them itself; it does not load a second model. Mac and iPhone share that decoding code and Metal kernels, but tune the kernels separately.

The Mac engine can also open **prepacked 4-bit weights** without quantizing them at launch. On an M4 Max, the same Qwen3.5-4B target opened in **0.35 s** prepacked versus **1.28 s** when quantized from FP32 at load time. That measures model opening, not time to the first reply.

<details>
<summary>Earlier self-speculation and DFlash measurements</summary>

### Measured on hardware

| On hardware · time to finish | Draft + verify | Autoregressive |
|:---|---:|---:|
| **M4 Max** · Nemotron-3B BF16 · 1,024 tokens | **14.63 s** | 19.22 s |
| **iPhone 15 Pro** · Qwen3.5-4B 4-bit · deadline prompt | **2.73 s** | 4.55 s |
| **iPhone 15 Pro** · same model · train-speed prompt | **2.26 s** | 4.64 s |

<sub>Mac: linear self-speculation, median of two runs per mode; the continuations differed. iPhone: DFlash with a separate drafter, one warm run per mode and prompt, 64-token limit, identical tokens within each pair. DFlash finished both replies sooner, but first readable text was later on one prompt and tied on the other. Compare within rows, not across devices.</sub>

</details>

## Downloads

GitHub hosts the [SDK releases](https://github.com/jimmy-yilong-li/DiffusorRT/releases), and [Hugging Face](https://huggingface.co/jimmylearnML) hosts the model packs. The iPhone app needs neither a computer nor the SDK.

| What you want | Where to get it |
|---|---|
| **Get Diffusor for iPhone** | [Free on the App Store](https://apps.apple.com/app/id6839914398) · [iPhone guide](./iphone/README.md) · [Support](./iphone/Support.md) |
| **Run local inference on Mac** | [Download the public SDK wheel (0.2.6)](https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/diffusor_rt-0.2.6-py3-none-any.whl) · [Checksums](https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/SHA256SUMS-sdk-0.2.6.txt). Follow the [Apple Silicon install steps](#install) for MLX. This is a portable Python wheel, not a compiled Metal or CUDA provider. |
| **Open the desktop GUI** | The [Mac chat window](./mac/README.md) ships in the SDK: install the GUI extra, then launch it with `diffusorrt gui`. The [Windows GUI](./windows/README.md) is a preview; there is no public CUDA bundle or standalone installer. |
| **Try the Android beta** | [Email Yilong Li](mailto:yli758@wisc.edu?subject=Diffusor%20Android%20beta) with your Android phone model to request an invite. |
| **Explore the native Mac runtime** | [Mac runtime preview](#mac-runtime). The public SDK and individual model packs are separate downloads. |

### iPhone model packs

On supported iPhones, Diffusor includes Qwen3.5-4B, its photo encoder and the CrossInfer drafter. You don’t need to download them again. On lower-memory iPhones, choose a compact model during setup (about 581 MB). For other models, open **Chat → Model & mode**. Add Whisper from **Private Meeting** when you want to record.

| Model | What it does | Download files |
|---|---|---|
| **Qwen3 MDLM · 0.6B** | Diffusion chat and in-place editing | [4-bit · 581 MB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3-MDLM-0.6B-Q4/tree/cf81b92b97162d9ae4a3bb5c6248030d24cfbbe5) · [FP16 · 1.21 GB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3-MDLM-0.6B/tree/a93203090ac497fe8392197c5c2d6b5790120a90) |
| **Qwen3 BD3LM · 0.6B** | Block diffusion chat | [4-bit · 581 MB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3-BD3LM-0.6B-Q4/tree/46b8da273e7effefd1f4c951077eb88ae0a5808a) · [FP16 · 1.21 GB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3-BD3LM-0.6B/tree/4176d8e2f120a886dfdc522f1db3feed762ed395) |
| **Nemotron-Labs-Diffusion · 3B** | One model for diffusion, self-speculation and autoregressive chat | [4-bit · 2.76 GB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Nemotron-Labs-Diffusion-3B-Q4/tree/0343d805c686cc0fb714bc64cc0e58d5ed2737df) |
| **Qwen3.5 · 4B** | Chat, photo questions and DFlash verification | [4-bit · 2.40 GB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3.5-4B-Q4-Photo/tree/4ddfef40a87f756f1ea07841a1a301f21f09b252) |
| **Vision encoder** | Encode photos for Qwen3.5 | [668 MB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3.5-4B-Vision-ANE/tree/8c33baee0f783bf0a2058b2f15e2064d51d445bc) |
| **CrossInfer drafter** | Draft on the Apple Neural Engine for Qwen3.5 | [4-bit · 617 MB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3.5-4B-DFlash-ANE-Q4/tree/650adf23a97d6d1edc8f45f2ab1700eb73514c90) |
| **Metal DFlash drafter** | Optional GPU drafter for the same Qwen3.5 model | [4-bit · 303 MB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Qwen3.5-4B-DFlash-Q4/tree/062263e612c4e322656d51be45e912f9e611b441) |
| **Whisper large-v3-turbo** | Optional speech recognition for Private Meeting | [1.12 GB](https://huggingface.co/jimmylearnML/DiffusorRT-iPhone-Whisper-large-v3-turbo/tree/e3d2c400584f1a0e61a251ef3f7a737d26434a9f) |

To download a complete pack on your computer, use the Hugging Face CLI. For example:

```bash
hf download jimmylearnML/DiffusorRT-iPhone-Qwen3-MDLM-0.6B-Q4 \
  --revision cf81b92b97162d9ae4a3bb5c6248030d24cfbbe5 --local-dir ./mdlm-0.6b-q4
```

Keep the pack directory intact: the weights alone are not an installation. For the public Mac SDK, follow the [Mac model setup](#install) instead.

## Desktop experience

<table>
<tr>
<td width="50%" valign="top">
<h3>⌘ Mac · Apple Silicon</h3>
<a href="./mac/README.md"><img src="./mac/assets/page-replay.png" alt="Actual installed Mac SDK: a real reply and recorded masked-sequence replay" width="100%"></a>
<p><strong>Install today.</strong> Local chat, saved conversations, cooperative Stop and recorded decode replay.</p>
<p><sub>Actual installed SDK 0.2.6 on Mac. The image shows a recorded decode replay, not a live performance benchmark.</sub></p>
<p><a href="./mac/README.md"><strong>Mac setup &amp; screenshots →</strong></a></p>
</td>
<td width="50%" valign="top">
<h3>▦ Windows · NVIDIA CUDA</h3>
<a href="./windows/README.md"><img src="./windows/assets/interface-preview.png" alt="Windows interface code rendered with labeled sample data; no CUDA execution" width="100%"></a>
<p><strong>Explore the interface.</strong> Masked-text rendering, model selection, conversation history and sampling controls.</p>
<p><sub>UI preview rendered from the PC frontend with sample data on Mac. Not a Windows machine capture or a GPU run.</sub></p>
<p><a href="./windows/README.md"><strong>Windows / WSL setup &amp; availability →</strong></a></p>
</td>
</tr>
</table>

- **See the decode:** observe a masked canvas becoming text; keep provisional
  frames separate from the final answer.
- **Keep it local:** conversations live on your machine. CLI and GUI reopen
  the same history.
- **Build on the framework:** use Python, CLI, optional TUI or HTTP without
  maintaining a separate model-loading pipeline.
- **Choose the platform deliberately:** one Python SDK, platform-specific
  acceleration. [Do not mix SDK/native release sets](./docs/product/sdk-0.2.6-installation.md).

## Install

### Mac — from install to first reply

Use **Python 3.11 on Apple Silicon**. No Git clone or native compiler build is
needed to install the library.

**1. Create an environment and install.**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "diffusor-rt[compiler,mlx-local,gui] @ https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/diffusor_rt-0.2.6-py3-none-any.whl"
```

Already using a Python 3.11 conda environment? Run just the `pip install`
line inside it. The package is distributed through GitHub Releases, not PyPI.

**2. Ask a question.**

```bash
diffusorrt run "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1" --prompt "What is 2+2?" --max-tokens 32
```

The first run downloads and prepares the model automatically. In the recorded
installed check, this prompt returned `2+2 equals 4.`. This example is a
functional check, not an accuracy benchmark.

**3. Open the chat window.**

```bash
diffusorrt gui "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1"
```

The window opens the model prepared in step 2. On Mac, the `gui` extra supplies
the WebKit window dependencies. Use `--browser` to open the page in your browser.
The separate native Swift App bundle is not part of this release.

### Windows — install the base SDK

Use **Python 3.11** in PowerShell. Calling the environment's Python directly
avoids changing PowerShell's activation-script policy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/diffusor_rt-0.2.6-py3-none-any.whl"
.\.venv\Scripts\python.exe -c "import diffusor_rt; print(diffusor_rt.__version__)"
.\.venv\Scripts\python.exe -m diffusor_rt --help
```

**Expected result: SDK version `0.2.6` and CLI help.** This installs the base
API and package tools, not accelerated model inference. The public Windows
CUDA wheel set is still pending; do not install Mac's `mlx-local` extra or
reuse a Linux provider. [Windows installation details](./windows/README.md#installation-experience).

WSL uses a separate Linux Python environment and Linux native libraries.
Windows DLLs cannot be used in WSL. Linux/A100 has its own acceptance and
release track.

## Installation experience

For the recommended **BD3 0.6B Mac path**:

| Stage | What you see | What happens |
|---|---|---|
| Install the SDK | pip downloads the wheel and requested dependencies | The SDK wheel itself is about **0.91 MB**; extras are separate and considerably larger. No model is loaded. |
| First model run | Download/preparation messages before the reply | About **1.5 GB** of source weights are downloaded and a roughly **3 GB** execution package is prepared. |
| Prepare disk space | Keep about **8.9 GiB free** for model preparation | This includes temporary-build headroom, not just the final cache. Python dependencies need additional space. |
| Run again | The prepared package is reused | The first-run download/conversion is not repeated. A new process still needs to load the model into memory. |
| Open chat | The prepared model and saved conversations appear | Type normally, watch the decode, stop a supported request or revisit history. |

Download and preparation time depend on your connection and hardware. We do
not promise a universal installation time or model speed.

<details>
<summary><strong>Check the installation and handle common first-run surprises</strong></summary>

```bash
python -c "import diffusor_rt; print(diffusor_rt.__version__)"
python -m diffusor_rt --help
diffusorrt models "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1" --json
```

These commands do not load model weights.

- **`doctor` says “not ready” before the first run:** prepare with `run` or
  `pull`. Exit status 1 here does not mean the library installation failed.
- **First launch takes longer:** it downloads and converts the model. Later
  launches reuse the prepared package.
- **No prepared model in the window:** run the step-2 command or `pull` first.
- **Missing an extra:** rerun the versioned wheel install command with the needed
  extras. The package is not currently installed by a plain PyPI-name command.
- **Offline use:** prepare online once, then add `--offline` to model commands.
  `doctor --offline` is metadata-only, not an inference-readiness check.
- **Low disk space:** source downloads and prepared packages both occupy space;
  the 8.9 GiB preparation allowance is not a RAM requirement.

</details>

<details>
<summary><strong>Upgrade without deleting your models or conversations</strong></summary>

Use the same release URL with `pip install --upgrade`. The checked
0.2.5-to-0.2.6 path preserved the prepared package and existing conversation.

Model-ID loading rebuilds stale execution packages when necessary. An explicit
package path remains pinned to that package. Keep your downloads and history;
do not erase them to resolve a version mismatch.

Older session identities can differ after model/configuration changes. Start a
new `--session` to preserve the old history, and delete a session only when you
intend to discard it. [Version pairing and checksums](./docs/product/sdk-0.2.6-installation.md).

</details>

## Python API

```python
from diffusor_rt import Engine

with Engine.from_pretrained(
    "dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1",
    backend="mlx_local",
) as engine:
    result = engine.generate("Hello!", max_tokens=32)
    print(result.text)
    print(result.elapsed_seconds)
```

Use `engine.chat_result(message)` for a structured conversation reply, or
`engine.chat(message)` for a string. The context manager closes the engine
and releases its resources. Model IDs resolve automatically; a prepared local
package path also works.

Try the standalone [quickstart script](./examples/quickstart.py) after installing
the wheel. [User index](./INDEX.md) · [Mac API examples](./mac/README.md#python-and-command-line).

## Install from source

Prefer to inspect or modify the SDK? The repository now contains the complete
Python package and both desktop-page implementations, matching SDK 0.2.6.
In your Python 3.11 environment on Apple Silicon:

```bash
git clone https://github.com/jimmy-yilong-li/DiffusorRT.git
cd DiffusorRT
python -m pip install -e "./python[compiler,mlx-local,gui]"
python -m diffusor_rt --help
```

On Windows, install the base SDK with `python -m pip install -e ./python`.
That does not supply a CUDA provider. The [source guide](./python/README.md)
maps the Mac and Windows UI code and explains what is included.
An explicit [SDK source archive](https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/diffusor-rt-sdk-0.2.6-source.tar.gz)
is also available; no Git clone is needed to inspect it.

## Command line

```bash
MODEL="dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1"

diffusorrt run "$MODEL" --prompt "Hello!"
diffusorrt chat "$MODEL" --session local-demo
diffusorrt run "$MODEL" --prompt-file ./prompt.txt
printf 'Hello!\n' | diffusorrt run "$MODEL" --prompt-file -
diffusorrt models "$MODEL" --json
```

In interactive chat, `/help` lists commands, `/new` opens a new conversation,
and `/multiline` starts a draft; finish with `/send` or discard with `/cancel`.
Use `--cache-root PATH` and `--data-root PATH` to choose local storage.

MLX replies run to model termination with a **1,024-token safety ceiling**.
Set `--max-tokens` for a smaller budget. GUI Stop takes effect at a supported
decode boundary, not in the middle of a GPU kernel.

### Model manager and local service

The optional TUI and HTTP adapter use the same library. Add their extras:

```bash
python -m pip install "diffusor-rt[compiler,mlx-local,gui,tui,serve] @ https://github.com/jimmy-yilong-li/DiffusorRT/releases/download/v0.2.6/diffusor_rt-0.2.6-py3-none-any.whl"
diffusorrt models
diffusorrt serve "$MODEL" --host 127.0.0.1 --port 8000
```

`diffusorrt models` without an ID opens the optional model manager in a terminal.
Run the HTTP service in its own terminal. The local server is not a hardened
public multi-user serving endpoint.

## Supported models and platforms

| Model | Public Mac path | Notes |
|---|---|---|
| **Qwen3-BD3LM 0.6B** | Recommended first run · MLX fp32 | Generate/chat; no private runtime needed. No infill/edit. |
| **Qwen3-MDLM 0.6B** | MLX fp32 baseline | Generate/chat; short-answer and infill quality remain limited. |
| **LLaDA-8B Instruct** | Existing MLX fp32 baseline | Much larger: about 32 GB prepared weights. A trailing `<\|eot_id\|>` may remain visible. |
| **Dream-7B** | Separate native runtime required | Its exact-D2F profile is not a standalone public-wheel path. |

The 0.2.6 installed walkthrough covered the two 0.6B models, CLI/API, persistent
chat, HTTP, upgrade and the Mac page/replay. It did not repeat a large-model run,
interactive TUI acceptance or Windows/CUDA hardware validation.

Small models can give wrong facts or arithmetic. A complete response is not an
accuracy guarantee. Mac sampling remains greedy; nonzero temperature is rejected.
The Windows CUDA sampling work has separate device evidence and distribution.

Conversations are stored in **plain, unencrypted local SQLite**. Summaries are
opt-in; applications can provide a `MemoryProvider`. Automatic long-term memory
collection is not enabled by default.

## Downloads and guides

- [Runtime, GUI and model pack downloads](#downloads)
- [SDK 0.2.6 release](https://github.com/jimmy-yilong-li/DiffusorRT/releases/tag/v0.2.6)
- [Mac installation and screenshots](./mac/README.md)
- [Windows / WSL installation and interface preview](./windows/README.md)
- [Matching SDK/native installations](./docs/product/sdk-0.2.6-installation.md)
- [User guide index](./INDEX.md) · [Report an issue](https://github.com/jimmy-yilong-li/DiffusorRT/issues)

The public download is `diffusor_rt-0.2.6-py3-none-any.whl`:

```text
SHA-256 86c9cee779bf65e127e3d5326caed806cf7bdada0d080ae41a5d540347116acb
```

The wheel and the published SDK source contain the Python modules and resources
needed to run the SDK, including both desktop-page interfaces. No native Mac
App bundle, CUDA provider or model weights are included. Earlier 0.2.0–0.2.4
downloads are retired; 0.2.5 remains the
previous SDK-only rollback reference.

## Citation and license

For research, cite the software version through [CITATION.cff](./CITATION.cff)
or GitHub's **Cite this repository** entry.

The SDK, Reference Compiler, NumPy reference and public MLX components are
[Apache-2.0](./LICENSE). Native backends and model weights retain their own
terms. The separate Swift App's distribution license remains unresolved.
[Licensing](./COPYRIGHT_AND_LICENSING.md) · [Security](./SECURITY.md).
