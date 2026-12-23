<div align="center">

<h1>Diffusor for iPhone</h1>
<p><strong>The Neural Engine drafts. The GPU verifies. The reply stays on your iPhone.</strong></p>

**[Diffusor 1.4 · Free on the App Store](https://apps.apple.com/app/id6839914398)**

[Setup](#getting-started) · [Benchmarks](#measured-on-iphone-15-pro) · [Support](./Support.md) · [Privacy](./PrivacyPolicy.md)

</div>

**“What did we decide?”** Open a meeting summary, tap **Chat to the Notes** and ask. Turn the answer into a follow-up email, then select a sentence in **Polish** to try a different tone. [DiffusorRT](../README.md) runs the models on your iPhone. Once they’re set up, you can work offline without a Diffusor account.

<p align="center">
<a href="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/62/30/46/623046ef-bfda-be93-ae2b-33be06be49d5/01-ask-about-your-meeting.png/600x0w.jpg"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/62/30/46/623046ef-bfda-be93-ae2b-33be06be49d5/01-ask-about-your-meeting.png/600x0w.jpg" width="30%" alt="Ask about decisions and action items in a saved meeting."></a>
<a href="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource221/v4/04/7b/a9/047ba96c-1603-d296-3514-c71992ddf99d/02-chat-with-text.png/600x0w.jpg"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource221/v4/04/7b/a9/047ba96c-1603-d296-3514-c71992ddf99d/02-chat-with-text.png/600x0w.jpg" width="30%" alt="Chat with a passage of text attached to a question."></a>
<a href="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/c4/62/6a/c4626a8e-ba1e-03ee-9228-28aadbc2bbe4/03-model-settings.png/600x0w.jpg"><img src="https://is1-ssl.mzstatic.com/image/thumb/PurpleSource211/v4/c4/62/6a/c4626a8e-ba1e-03ee-9228-28aadbc2bbe4/03-model-settings.png/600x0w.jpg" width="30%" alt="Choose a model and adjust thinking and response length."></a>
</p>

## Getting started

Keep Diffusor open during **Setting Up**. When the chat model is ready, tap **Continue to Chat**. You can add speech later.

- **Text chat** works on iOS 17 or later. On supported iPhones, the app includes Qwen3.5-4B, its photo encoder and the CrossInfer drafter. On lower-memory phones, choose the compact chat model during setup (about 581 MB).
- **Photos, inline Polish, CrossInfer and recording** require iOS 18 or later. For photo chat and meeting summaries, use an iPhone with at least 8 GB of memory, such as iPhone 15 Pro.
- **Optional models** download from Hugging Face. You can switch apps during a download. Return to finish setup. An app or iOS update may repeat preparation without downloading the same model again.

## Try it on your iPhone

| In Diffusor | What to try |
|---|---|
| **Chat** | Paste a passage and ask for the most important deadline. The passage stays attached for follow-up questions. |
| **Photos** | Choose the standard Qwen3.5 model. Tap **+ → Photo Library**, ask about the image, then ask about a detail without attaching it again. |
| **Polish** | Select a sentence, change its tone and compare the suggestion with your original. Keep only the edits you want. |
| **Private Meeting** | Download Whisper once (1.12 GB). With everyone’s permission, record with Diffusor open. The app saves the transcript, not the audio. Tap **Summarize**, then **Chat to the Notes**. |

## Choose how the phone decodes

In **Chat → Model & mode**, compare one-token-at-a-time **Autoregressive** decoding with three ways to draft several tokens at once. Only verified text appears in a speculative reply.

| Mode | Who drafts? | Who verifies? |
|---|---|---|
| **DFlash (CrossInfer)** | A diffusion model on the Apple Neural Engine | Qwen3.5-4B on the GPU checks the block in one pass. |
| **DFlash** | An optional 303 MB drafter on the GPU | The same Qwen3.5-4B on the GPU. No second copy of the target is needed. |
| **Self-Speculation** | Nemotron-3B itself | The same Nemotron model. One download also supports diffusion and autoregressive chat. |

Open **Settings** to manage downloaded models or adjust response length, thinking and temperature for supported models. [How DFlash works](../DFlash/README.md) · [Model packs](../README.md#iphone-model-packs)

## Measured on iPhone 15 Pro

**The same 64-token arithmetic answer took 4.78 seconds with autoregressive decoding, 2.13 with Metal DFlash and 2.43 with CrossInfer.** These November 2026 measurements used a warm development build before 1.4. Times run from tapping Send to the completed reply.

| Prompt | Reply tokens | Autoregressive | Metal DFlash | DFlash (CrossInfer) |
|---|---:|---:|---:|---:|
| Train arithmetic | 64 | 4.78 s | **2.13 s** | **2.43 s** |
| Describe the Great Wall in Chinese | 32 | 2.78 s | 2.69 s | 2.67 s |
| Summarize twelve days of maintenance notes | 21 | 3.98 s | 3.73 s | **3.55 s** |

Each row is one warm run per mode with the same 4-bit Qwen3.5-4B target. All three modes returned the same reply for each prompt. Which route finished first depended on the text: the GPU drafter won on arithmetic, while CrossInfer finished the summary first.

**Self-speculation, without a second model:** in a separate Nemotron-3B 4-bit test, a counting prompt finished **14–19% sooner** than autoregressive decoding across two runs. A story prompt did not show the same consistent gain.

[DiffusorRT home](../README.md) · [Support and feedback](./Support.md) · [Privacy policy](./PrivacyPolicy.md) · [Original DFlash project](https://github.com/z-lab/dflash)
