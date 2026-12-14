# Diffusor for iPhone

**The Neural Engine drafts. The GPU verifies. The reply stays on your iPhone.** Diffusor is the app; DiffusorRT is the local inference engine behind it. With **DFlash (CrossInfer)**, a small diffusion model drafts several tokens at once on the Apple Neural Engine. Qwen3.5-4B checks the block on the Metal GPU, so one pass can confirm several words' worth of text.

**We’re looking for beta testers for Diffusor 1.4 on iPhone.** [Email Yilong Li](mailto:yli758@wisc.edu?subject=Diffusor%20iOS%20beta) with your iPhone model to request an invite. [Android beta →](../README.md#mobile-beta)

## Choose how the phone decodes

| In Chat → Model & mode | Who drafts? | Who verifies? |
|---|---|---|
| **Self-Speculation · Nemotron-3B** | Nemotron itself, several tokens at a time | The same Nemotron model. No separate drafter to download. |
| **DFlash · Qwen3.5-4B** | A small diffusion drafter on the GPU | Qwen3.5 on the same GPU |
| **DFlash (CrossInfer) · Qwen3.5-4B** | A diffusion drafter on the Apple Neural Engine | The same Qwen3.5 target on the GPU |

In the iOS 18+ pre-release, the Qwen3.5 target and CrossInfer drafter come with the app. After **Setting Up**, tap **Continue to Chat** and send a message. To compare modes yourself, open **Model & mode**: the optional Metal DFlash drafter uses the same target, and **Autoregressive** is the one-token-at-a-time baseline. Nemotron is a separate 4-bit download with its own diffusion, self-speculative and autoregressive modes.

<table>
<tr><th>Nemotron drafting for itself</th><th>DFlash drafting for Qwen3.5</th></tr>
<tr>
<td align="center"><a href="../docs/product/assets/iphone15pro-nemotron-self-speculation.png"><img src="../docs/product/assets/iphone15pro-nemotron-self-speculation.png" width="260" alt="Nemotron counting on iPhone, with 19 confirmed and 20 proposed."></a></td>
<td align="center"><a href="../DFlash/assets/iphone15pro-dflash-live.png"><img src="../DFlash/assets/iphone15pro-dflash-live.png" width="260" alt="Qwen3.5 running Metal DFlash in iPhone chat, with proposed words beneath the confirmed reply."></a></td>
</tr>
</table>

These earlier iPhone 15 Pro captures show draft tokens separately. In today's chat, only confirmed text appears in the reply.

## Measured on iPhone 15 Pro

**The same 64-token arithmetic answer went from 4.78 seconds to 2.13 with Metal DFlash and 2.43 with CrossInfer.** The table shows what the user waited: from tapping Send to the completed reply, with the models warm.

| Prompt | Reply tokens | Autoregressive | Metal DFlash | DFlash (CrossInfer) |
|---|---:|---:|---:|---:|
| Train arithmetic | 64 | 4.78 s | **2.13 s** | **2.43 s** |
| Describe the Great Wall in Chinese | 32 | 2.78 s | 2.69 s | 2.67 s |
| Summarize twelve days of maintenance notes | 21 | 3.98 s | 3.73 s | **3.55 s** |

Each row is one warm run per mode with the same 4-bit Qwen3.5-4B target. All three modes returned the same reply for each prompt. Which route finished first depended on the text: the GPU drafter won on arithmetic, while CrossInfer finished the summary first.

**Self-speculation, without a second model:** in a separate Nemotron-3B 4-bit test, a counting prompt finished **14–19% sooner** than autoregressive decoding across two runs. A story prompt did not show the same consistent gain.

[DiffusorRT home](../README.md) · [Ready-to-load model packs](../README.md#iphone-model-packs) · [Original DFlash project](https://github.com/z-lab/dflash)
