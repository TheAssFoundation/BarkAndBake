# Local reference generation

Model Lab opens in **Create an asset**. Choose an installed image backend or import a still. Image generation stages a native-resolution PNG in the reference slot after the worker has exited and the supervisor has verified memory reclamation. **Accept Reference** opens the existing mesh screen; shape and textured generation still require their own explicit clicks. You can return to reference creation without resetting mesh settings. Switching image models restores each model's own prompt and settings. **Save Reference** saves the original PNG, with generation metadata in its `bark-and-bake` iTXt field. Mesh assets keep a `reference_provenance.json` sidecar.

Use **Asset-reference prompt mode** to append the visible editable paragraph after your prompt. Turn it off for ordinary image generation. Aspect presets explicitly update the width and height fields, rounded to multiples of 16. All image sizes on screen are native model output: there is no resampling or upscaling stage. Reference images default to CPU VAE decoding after releasing the ROCm diffusion pipeline. Qwen and FLUX use CPU VAE decoding even when an older preset asked for the GPU. Z-Image's optional ROCm decode runs only if it fits a fresh memory check after diffusion; otherwise it uses CPU without changing the seed, dimensions, steps, precision or tiling. Tiled VAE decoding is a separate option that may change pixel-level results. Set a fixed seed by unchecking randomization.

## Install

The image worker defaults to the configured backend Python. A separate environment can be selected with `--image-python`. The workstation integration uses Python 3.11, ROCm PyTorch `2.10.0+rocm7.0`, Diffusers `0.43.0`, Transformers `5.24.1`, Accelerate `1.16.0`, Safetensors `0.8.0`, Hugging Face Hub `2.5.0`, and Pillow. Install native ROCm PyTorch appropriate for the card; a CPU or CUDA build does not qualify. In the existing Model Lab launcher layout:

```sh
python -m scripts.setup_image_models /path/to/Model-Lab-Models/image z-image
python -m scripts.setup_image_models /path/to/Model-Lab-Models/image flux-klein-base-4b
```

Use the worker environment's Python for the command. `--revision` pins an official Hub commit; the model installer uses a cached Diffusers snapshot with no executable model code. Model Lab reads `MODEL_LIBRARY/image` unless `--image-library` is supplied. Refresh the image selector after install. Models appear only when a compatible local Diffusers index and required component weights are present. To use a trusted custom, unquantized safetensors model, place its Diffusers export in an image library subfolder and add `bark-image.json`, for example `{"profile":"z-image","revision":"my-reference-model-v1"}`. Check its actual license separately. The adapter profile supplies capabilities and parameters; an arbitrary model class, Python pipeline, `.ckpt` file or quantized checkpoint is not an interchangeable Diffusers model.

## Models and licenses

| Profile | Capabilities and default sampling | Weight files, native per-axis limit in UI | License |
| --- | --- | --- | --- |
| [Z-Image Base](https://huggingface.co/Tongyi-MAI/Z-Image) · `z-image` | Text to image. Negative prompt, CFG, CFG normalization and truncation. 42 steps. | ~19 GiB; 2048 px | Apache-2.0 |
| [FLUX.2 Klein 4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) · `flux-klein-base-4b` | Text to image and optional edit input. CFG, 50 steps. Diffusers accepts negative embeddings, not a negative-prompt string. | ~15 GiB; 2048 px | Apache-2.0 |
| [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) · `qwen-image-2512` | Text to image. Negative prompt and true CFG, 50 steps, 1328 px default. | ~54 GiB; 1664 px | Apache-2.0 |
| [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) · `qwen-image-edit-2511` | Edit only; requires an image. Negative prompt and true CFG, 40 steps. | ~54 GiB; 1664 px | Apache-2.0 |
| [FLUX.2 dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) · `flux2-dev` | Text to image and optional edit input. Embedded guidance, 50 steps. | ~105 GiB; 2048 px | FLUX [dev] Non-Commercial |
| [FLUX.2 Klein 4B distilled](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · `flux-klein-4b` | Text to image and optional edit input. Four steps. No effective CFG control. | ~15 GiB; 2048 px | Apache-2.0 |
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) · `z-image-turbo` | Text to image with nine steps by default. No effective guidance or negative prompt. | ~31 GiB on Hub; 1536 px | Apache-2.0 |

The sizes are checkpoint bytes, separate from resident runtime memory. Native size limits are interface bounds, not a promise that a request will fit. Apache-2.0 does not restrict commercial model use or generated outputs. Redistributing Apache-licensed weights requires the license, applicable notices and identification of changes under its terms. Third-party rights in an input or an output still apply.

FLUX.2 dev needs independent [BFL license review](https://github.com/black-forest-labs/flux2/blob/main/model_licenses/LICENSE-FLUX-DEV), licensed Hub access or an independently obtained authorized Diffusers snapshot. The non-commercial license restricts running or distributing the model to the specified non-commercial, non-production purposes and imposes notice requirements. It separately permits downstream use of outputs, including commercial use subject to its terms; this is not permission to run the weights commercially. Review the output restrictions and requirements in §2(d–e) and redistribution requirements in §3 of the license. The application does not ship any of these weights or accept gated terms on the operator's behalf. Klein 9B variants are also gated; the registered Klein profiles are the Apache-licensed 4B variants.

## ROCm and memory

The shared lease serializes image and mesh workers. The kernel scope has host memory limits and disables worker swap for image jobs. The image worker matches HIP to the AMD adapter's PCI counter, keeps an extra 512 MiB of headroom above the configured desktop reserve, and applies a PyTorch allocator ceiling. It checks for pressure while using the GPU and checks the worker's remaining RAM before CPU decode. It records the actual decode device, adapter VRAM at the stage boundary, peak VRAM and RAM, and elapsed time. Scan `last-worker-memory.json` under the app's state root for retained failed-job evidence. Cancellation stops the isolated scope and requires the same reclamation proof as completion. A failed or cancelled regeneration leaves the last reviewed image and any completed mesh intact.

- Smaller profiles offer single-block CPU offload. Base Z-Image and Klein also expose whole-model offload: the text encoder and diffusion transformer move to the GPU as needed, so the largest component must fit. BF16 is the default; FP32 is exposed on the two base profiles with a separate admission estimate.
- Qwen and FLUX.2 dev use experimental disk-streamed transformer weights and a CPU-backed text encoder. Transformer weights are read from the official safetensors at their existing precision, without a second full checkpoint on disk. The text encoder still needs admitted system RAM. FLUX.2 dev's ~45 GiB encoder is usually beyond the safe budget on this 64 GB workstation.
- The worker uses PyTorch SDPA. Z-Image splits long attention queries into batches to bound the ROCm math fallback's intermediate memory. Each query still sees every key; the checkpoint, output dimensions, sampler and requested number of steps are preserved. Image-edit VAE encoding stays on CPU and transfers encoded conditioning to the device expected by the pipeline.
- FLUX.2 Klein uses the text encoder's hidden states directly. Block offload can then operate on its individual encoder layers without running the unused vocabulary projection.

## Controlled comparison and workstation results

Use the guarded benchmark runner for vehicles, characters, creatures, organic props, translucent materials, and complex clothing:

```sh
python -m scripts.benchmark_image_models /path/to/Model-Lab-Models/image /path/to/review \
  --model z-image --model flux-klein-base-4b --model qwen-image-2512 \
  --size 1024 --steps 36 --tiled
```

Compare the same prompt and seed for each model. Assess prompt adherence, silhouette, component separation, material fidelity, fine detail, and anatomy at full size. Inspect the accepted reference's matte and resulting mesh for occlusion artifacts and lost shapes. Run edit-only models separately with the same source PNG and editing instruction. A native resolution or a successful export does not by itself prove downstream quality.

| Workstation test | Result |
| --- | --- |
| FLUX.2 Klein 4B Base, 512², 3 steps, BF16, block offload, seed 1234 | Native ROCm produced PNG in **119.16 s** during initial setup. Absolute adapter peak **12.00 GiB** (baseline **3.33 GiB**); PyTorch allocated peak **8.02 GiB**; worker resident peak **22.16 GiB**, cgroup peak **31.17 GiB**, worker swap **512 MiB**, peak whole-host used RAM **37.57 GiB**, peak host swap **10.86 GiB**. This was a compatibility smoke, not a quality comparison. The image worker now disables swap. |
| FLUX.2 Klein 4B Base, 1024², 24 steps, BF16, block offload, untiled VAE | All 24 denoising steps ran. AMDGPU logged `gfx_0.0.0` ring resets before PNG publication. Adapter usage remained ~4 GiB over baseline after the scope exited, so the shared supervisor refused further GPU admission. No mesh was started and no incomplete reference was published. |
| Z-Image Base, 2048×1152, 48 steps, CFG 4, BF16, block offload (original path) | The last progress was step 27/48. Adapter VRAM peaked at **16,113 MiB**, crossing the **2,048 MiB** desktop reserve. The supervisor stopped the isolated worker, and the adapter later returned to baseline. |
| Z-Image Base, same prompt and settings, bounded attention and untiled CPU VAE | Native PNG in **661.85 s**, seed **2985659498**. Peak adapter usage **8,986 MiB** (baseline **2,782 MiB**), worker resident peak **27.22 GiB**, worker swap **0**. Scope and GPU memory reclamation verified. |
| Other model/quality comparisons and new image-to-mesh runs | Installed profiles and the experimental adapters have not all been qualified on this GPU. |

A local Gradio integration check passed with the already rendered 512² PNG and test workers: review prevented mesh inference, fixed-seed regeneration and backend switching preserved the controls, failed and cancelled jobs kept the last successful image, Save Reference kept the native PNG and its metadata, and both accepting and importing reached the same mesh request path. This check does not qualify live TRELLIS or Hunyuan changes after a new diffusion job.
