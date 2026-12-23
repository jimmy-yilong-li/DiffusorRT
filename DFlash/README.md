<div align="center">

<sub><strong>DIFFUSORRT RESEARCH &nbsp; / &nbsp; MOBILE INFERENCE</strong></sub>
<h1>DFlash on iPhone</h1>
<p><strong>A diffusion model drafts. A 4B language model verifies. Both fit on an iPhone.</strong></p>

**[Diffusor 1.4 · Free on the App Store](https://apps.apple.com/app/id6839914398)**

[iPhone guide](../iphone/README.md) · [CrossInfer](#cross-accelerator-inference) · [Results](#on-device-results) · [Home](../README.md)

</div>

In **Chat → Model & mode**, choose where to run the drafter. Both options use the same 4-bit Qwen3.5-4B target on the GPU. The target checks several proposed tokens in a single pass and shows only confirmed text.

| Mode | Drafts on | What you need |
|---|---|---|
| **DFlash (CrossInfer)** | Apple Neural Engine | Included on supported iPhones with iOS 18 or later |
| **DFlash** | Metal GPU | Optional 303 MB drafter, available in the app |

## Cross-Accelerator Inference

**CrossInfer assigns drafting to the Neural Engine and verification to the GPU.** In a November 2026 test on iPhone 15 Pro, a 64-token arithmetic answer took **2.43 s** with CrossInfer, down from **4.78 s** with autoregressive decoding. Metal DFlash finished that answer in **2.13 s**. CrossInfer was fastest on a summary of maintenance notes. [Compare all three modes on the same prompts](../iphone/README.md#measured-on-iphone-15-pro).

## On-device results

| iPhone 15 Pro · time from Send to completed reply | Autoregressive | DFlash | Speedup |
|:---|---:|---:|---:|
| Make a deadline request sound polite | 4.55 s | **2.73 s** | **1.67×** |
| Work out a train’s average speed | 4.64 s | **2.26 s** | **2.05×** |

In this earlier GPU-only test, both modes produced the same tokens for each prompt. These were two warm comparisons in the **Metal** app, one run per mode and prompt with a 64-token limit. The gain was in **finishing the reply**, not in showing its first word.

<details>
<summary>Early Metal DFlash screenshots on iPhone 15 Pro</summary>

<table>
<tr><th>1 · Choose DFlash</th><th>2 · Watch it draft</th><th>3 · Read the reply</th></tr>
<tr>
<td width="33%"><a href="./assets/iphone15pro-dflash-picker.png"><img src="./assets/iphone15pro-dflash-picker.png" width="320" alt="On iPhone, Qwen3.5 · DFlash is selected in Model &amp; mode."></a></td>
<td width="33%"><a href="./assets/iphone15pro-dflash-live.png"><img src="./assets/iphone15pro-dflash-live.png" width="320" alt="During the reply, Here is verified while a lighter line shows the drafter’s unverified proposal."></a></td>
<td width="33%"><a href="./assets/iphone15pro-dflash-reply.png"><img src="./assets/iphone15pro-dflash-reply.png" width="320" alt="The completed Qwen3.5 DFlash reply offers polite ways to request the report by Friday."></a></td>
</tr>
</table>

These captures show the original draft display. Diffusor 1.4 shows only confirmed text in the reply.

</details>

[Original DFlash project](https://github.com/z-lab/dflash) · [iPhone model packs](../README.md#iphone-model-packs) · [Support](../iphone/Support.md)
