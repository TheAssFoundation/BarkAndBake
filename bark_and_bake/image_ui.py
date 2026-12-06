# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Reference-stage controls. All publication and job ownership is server-side."""

from math import isfinite

import gradio as gr

from bark_and_bake.image_models import ASPECTS, MODEL_USE, PROFILES, SEED_MAX, dimensions_for_aspect
from bark_and_bake.models import BackendError, Cancelled
from bark_and_bake.reference import example_reference


OFFLOAD = {"blocks": "CPU offload · one block at a time", "model": "CPU offload · one model at a time",
           "disk": "Stream diffusion weights from disk"}
PRECISION = {"bf16": "BF16 · unquantized", "fp32": "FP32 · unquantized"}


class ReferenceScreen:
    def __init__(self, controller, preferences_key):
        self.controller = controller
        self.worker = controller.image_worker
        models = self.models()
        default = next(iter(models), None)
        with gr.Group() as self.panel:
            gr.Markdown("## Create an asset\nGenerate a reference for review, or import an existing still.")
            self.entry = gr.Radio(["Generate a reference", "Import an existing image"], show_label=False,
                                  value="Generate a reference" if default else "Import an existing image")
            with gr.Group(visible=bool(default)) as self.generate_panel:
                with gr.Row():
                    self.model = gr.Dropdown(self.choices(models), value=default, label="Image backend")
                    self.reload = gr.Button("Refresh image models", size="sm", scale=0)
                self.detail = gr.Markdown()
                with gr.Accordion("Available adapters and installation", open=False):
                    path = str(self.worker.library.root) if self.worker else "No image library is configured"
                    gr.Markdown(f"**Local model library:** `{path}`\n\n" + "\n".join(
                        f"- [{profile.name}](https://huggingface.co/{profile.repository}) · {MODEL_USE[profile.use]}"
                        f" · {profile.license}"
                        for profile in PROFILES.values()
                    ))
                prompt = gr.Textbox(label="Prompt", lines=4, elem_id="reference-prompt",
                                    placeholder="Describe the image or the change you want.")
                negative = gr.Textbox(label="Negative prompt", lines=2)
                self.source = gr.Image(type="pil", format="png", label="Image to edit", height=250)
                asset_mode = gr.Checkbox(False, label="Asset-reference prompt mode")
                asset_prompt = gr.Textbox(label="Editable additions appended to the prompt", lines=4, visible=False)
                asset_mode.change(lambda active: gr.update(visible=active), asset_mode, asset_prompt, queue=False,
                                  api_visibility="private")
                with gr.Row():
                    self.aspect = gr.Dropdown(["Custom", *ASPECTS], value="Custom", label="Aspect preset")
                    width = gr.Number(label="Native width", precision=0)
                    height = gr.Number(label="Native height", precision=0)
                with gr.Row():
                    steps = gr.Slider(1, 100, 42, step=1, label="Sampling steps")
                    guidance = gr.Slider(0, 16, 4, step=.1, label="Guidance")
                    seed = gr.Number(label="Seed", precision=0, minimum=0, maximum=SEED_MAX)
                    randomize = gr.Checkbox(True, label="Randomize seed on each generation")
                with gr.Accordion("Precision, offload and advanced settings", open=False):
                    precision = gr.Dropdown([(label, key) for key, label in PRECISION.items()], value="bf16",
                                            label="Precision")
                    offload = gr.Dropdown([(label, key) for key, label in OFFLOAD.items()], value="blocks",
                                          label="Offload")
                    tiled = gr.Checkbox(False, label="Tiled VAE decoding",
                                        info="Explicit memory-saving option; tiling can change pixel-level results.")
                    vae_device = gr.Dropdown([("CPU", "cpu"), ("ROCm GPU", "gpu")],
                                             value=models[default].profile.vae_devices[0] if default else "gpu",
                                             visible=bool(default and len(models[default].profile.vae_devices) > 1),
                                             label="VAE decoding device",
                                             info="ROCm decode requires a fresh VRAM check after diffusion, otherwise decoding uses CPU.")
                    normalize = gr.Checkbox(False, label="Normalize CFG")
                    truncation = gr.Slider(0, 1, 1, step=.01, label="CFG truncation")
                self.generate = gr.Button("Generate Reference", variant="primary")
                self.controls = dict(prompt=prompt, negative_prompt=negative, asset_mode=asset_mode,
                                     asset_prompt=asset_prompt, width=width, height=height, steps=steps,
                                     guidance=guidance, seed=seed, randomize=randomize, precision=precision,
                                     offload=offload, tiled_vae=tiled, cfg_normalization=normalize,
                                     cfg_truncation=truncation, vae_device=vae_device)
            with gr.Group(visible=not bool(default)) as self.import_panel:
                self.upload = gr.Image(type="pil", format="png", image_mode="RGBA", label="Import reference", height=260)
                self.use_import = gr.Button("Use Imported Reference", variant="primary")
                gr.Button("Load original sample", size="sm").click(
                    example_reference, outputs=self.upload, queue=False, api_visibility="private")
            with gr.Group(visible=False) as self.review:
                self.preview = gr.Image(type="pil", format="png", label="Reference review · native PNG",
                                        interactive=False, height=610, buttons=["fullscreen"])
                self.metadata = gr.Markdown()
                with gr.Row():
                    self.accept = gr.Button("Accept Reference", variant="primary")
                    self.regenerate = gr.Button("Regenerate Reference")
                    self.edit = gr.Button("Edit Prompt")
                    self.import_different = gr.Button("Import Different Reference")
                    self.save = gr.Button("Save Reference")
                    self.download = gr.DownloadButton("Download PNG", visible=False)
            self.status = gr.Markdown("Ready for a reference.")
            with gr.Row():
                self.browse = gr.Button("Browse saved assets")
                self.cancel = gr.Button("Cancel this page’s job", variant="stop")
        self.reference_id = gr.State()
        self.current_model = gr.State(default)
        self.preferences = gr.BrowserState({}, storage_key="bark-bake-image-v1", secret=preferences_key)

    def models(self):
        return self.worker.library.installed() if self.worker else {}

    @staticmethod
    def choices(models):
        return [(f"{model.profile.name} · {MODEL_USE[model.profile.use]}" + (
            f" · {key}" if key != model.profile_key else ""), key) for key, model in models.items()]

    @staticmethod
    def pick_entry(value):
        generating = value == "Generate a reference"
        return gr.update(visible=generating), gr.update(visible=not generating)

    def update_form(self, key, previous, stored, *values, remember=True):
        stored = dict(stored) if isinstance(stored, dict) else {}
        settings = dict(stored.get("models", {})) if isinstance(stored.get("models"), dict) else {}
        if remember and previous:
            settings[previous] = dict(zip(self.controls, values))
        installed = self.models().get(key)
        if not installed:
            return (None, {"models": settings}, "No installed image models. Import a still or add a model and refresh.",
                    gr.update(visible=False, value=None), gr.update(interactive=False),
                    *[gr.skip() for _ in self.controls])
        profile = installed.profile
        options = profile.defaults()
        saved = settings.get(key)
        if isinstance(saved, dict):
            for name, default in options.items():
                value = saved.get(name)
                if isinstance(default, str) and isinstance(value, str) and len(value) <= 8000:
                    options[name] = value
                elif isinstance(default, bool) and isinstance(value, bool):
                    options[name] = value
                elif type(default) in (int, float) and type(value) in (int, float) and isfinite(value):
                    options[name] = value
        visible = {"negative_prompt": profile.negative, "guidance": profile.guidance_arg is not None,
                   "asset_prompt": bool(options["asset_mode"]), "cfg_normalization": "cfg_normalization" in profile.advanced,
                   "cfg_truncation": "cfg_truncation" in profile.advanced}
        updates = []
        for name in self.controls:
            value = options[name]
            if name == "precision":
                choices = [(PRECISION[option], option) for option in profile.precision]
                updates.append(gr.update(choices=choices, value=value if value in profile.precision else profile.precision[0]))
            elif name == "offload":
                choices = [(OFFLOAD[option], option) for option in profile.offload]
                updates.append(gr.update(choices=choices, value=value if value in profile.offload else profile.offload[0]))
            elif name == "vae_device":
                devices = profile.vae_devices
                updates.append(gr.update(visible=len(devices) > 1, value=value if value in devices else devices[0]))
            elif name == "steps":
                updates.append(gr.update(maximum=profile.max_steps, value=max(1, min(profile.max_steps, int(value)))))
            else:
                updates.append(gr.update(value=value, visible=visible.get(name, True)))
        weight = sum(installed.component_bytes.values()) / 1024**3
        details = (f"**{profile.name}** · {MODEL_USE[profile.use]} · {profile.license} · {weight:.1f} GiB checkpoints. "
                   f"Native generation up to {profile.max_edge} px per axis within the live admission budget. "
                   "Diffusers + Transformers + native ROCm PyTorch. No automatic upscaling.")
        if profile.offload == ("disk",):
            details += " Experimental streamed diffusion offload; the text encoder still needs system RAM."
        if len(profile.vae_devices) > 1:
            details += " CPU decoding is the default to reserve more VRAM for diffusion."
        else:
            details += " CPU VAE decoding starts after the ROCm diffusion models have been released."
        if profile.use == "both":
            details += " Leave the input image empty for text to image."
        return (key, {"selected": key, "models": settings}, details,
                gr.update(visible=profile.use != "generate", value=None), gr.update(interactive=True), *updates)

    def wire(self, ui, session, mesh_image, mesh_panels, back):
        private = dict(queue=False, api_visibility="private", show_progress="hidden")
        form_outputs = [self.current_model, self.preferences, self.detail, self.source, self.generate,
                        *self.controls.values()]
        form_inputs = [self.model, self.current_model, self.preferences, *self.controls.values()]

        def restore(saved):
            models = self.models()
            selected = saved.get("selected") if isinstance(saved, dict) else None
            selected = selected if selected in models else next(iter(models), None)
            entry = "Generate a reference" if selected else "Import an existing image"
            return (gr.update(choices=self.choices(models), value=selected), entry, *self.pick_entry(entry),
                    *self.update_form(selected, None, saved, remember=False))

        ui.load(restore, self.preferences,
                [self.model, self.entry, self.generate_panel, self.import_panel, *form_outputs], **private)

        def refresh(current, saved, *values):
            models = self.models()
            selected = current if current in models else next(iter(models), None)
            return gr.update(choices=self.choices(models), value=selected), *self.update_form(selected, current, saved, *values)

        self.reload.click(refresh, [self.current_model, self.preferences, *self.controls.values()],
                          [self.model, *form_outputs], **private)
        self.model.input(self.update_form, form_inputs, form_outputs, **private)

        def persist(key, saved, *values):
            models = dict(saved.get("models", {})) if isinstance(saved, dict) and isinstance(saved.get("models"), dict) else {}
            if key is not None:
                models[key] = dict(zip(self.controls, values))
            return {"selected": key, "models": models}

        gr.on([component.input for component in self.controls.values()], persist,
              [self.current_model, self.preferences, *self.controls.values()], self.preferences,
              trigger_mode="always_last", **private)
        width, height = self.controls["width"], self.controls["height"]

        def resize(aspect, x, y, key):
            model = self.models().get(key)
            if not model or not x or not y:
                return gr.skip(), gr.skip()
            return dimensions_for_aspect(aspect, x, y, model.profile.max_edge)

        self.aspect.input(resize, [self.aspect, width, height, self.model], [width, height], **private).then(
            persist, [self.current_model, self.preferences, *self.controls.values()], self.preferences, **private)
        self.entry.change(self.pick_entry, self.entry, [self.generate_panel, self.import_panel], **private)

        def generate(page, key, source, *values, progress=gr.Progress()):
            try:
                model = self.models().get(key)
                if not model:
                    raise BackendError("Choose an installed image backend.")
                source = source if model.profile.use != "generate" else None
                reference, identity, _ = self.controller.generate_image(
                    page, key, dict(zip(self.controls, values)), source,
                    lambda amount, detail: progress(amount, desc=detail))
            except (BackendError, ValueError, OSError) as error:
                label = "Cancelled" if isinstance(error, Cancelled) else "Image generation failed"
                return (*[gr.skip()] * 6, f"**{label}:** {str(error)}")
            image = reference.image()
            seed = reference.metadata["settings"]["seed"]
            return (identity, image, image, gr.update(visible=True), gr.update(visible=False, value=None),
                    f"**{image.width}×{image.height} native PNG** · {model.profile.name} · seed `{seed}`",
                    "Worker reclaimed. Review the image before accepting it.")

        inputs = [session, self.model, self.source, *self.controls.values()]
        outputs = [self.reference_id, self.preview, mesh_image, self.review, self.download, self.metadata, self.status]
        self.generate.click(generate, inputs, outputs, api_name="generate_reference", concurrency_limit=8)
        self.regenerate.click(generate, inputs, outputs, api_name="regenerate_reference", concurrency_limit=8)

        def to_mesh(page, identity, image=None):
            try:
                if image is not None:
                    _, identity, _ = self.controller.import_reference(page, image)
                accepted = self.controller.accept_reference(page, identity)
            except (BackendError, ValueError, OSError) as error:
                raise gr.Error(str(error)) from error
            updated_metadata = (f"**{accepted.width}×{accepted.height} imported reference**"
                                if image is not None else gr.skip())
            updated_download = gr.update(visible=False, value=None) if image is not None else gr.skip()
            return (identity, accepted, accepted, updated_metadata, updated_download,
                    gr.update(visible=True), gr.update(visible=False),
                    *[gr.update(visible=True) for _ in mesh_panels])

        navigation = [self.reference_id, self.preview, mesh_image, self.metadata, self.download,
                      self.review, self.panel, *mesh_panels]
        self.accept.click(to_mesh, [session, self.reference_id], navigation, queue=False, api_name="accept_reference")

        def use_import(page, image):
            if image is None:
                raise gr.Error("Choose an existing image first.")
            return to_mesh(page, None, image)

        self.use_import.click(use_import, [session, self.upload], navigation, queue=False, api_name="import_reference")

        def save(page, identity):
            try:
                return gr.update(value=self.controller.save_reference(page, identity), visible=True)
            except (BackendError, ValueError, OSError) as error:
                raise gr.Error(str(error)) from error

        self.save.click(save, [session, self.reference_id], self.download, queue=False, api_name="save_reference")
        self.cancel.click(self.controller.cancel, session, self.status, queue=False, api_name="cancel_reference_job")
        self.import_different.click(lambda: "Import an existing image", outputs=self.entry, **private)
        self.edit.click(lambda: ("Generate a reference", *self.pick_entry("Generate a reference")),
                        outputs=[self.entry, self.generate_panel, self.import_panel], **private).then(
            None, js="() => { document.querySelector('#reference-prompt textarea')?.focus(); }", **private)
        back.click(lambda: (gr.update(visible=True), *[gr.update(visible=False) for _ in mesh_panels]),
                   outputs=[self.panel, *mesh_panels], **private)
        self.browse.click(lambda: (gr.update(visible=False), *[gr.update(visible=True) for _ in mesh_panels]),
                          outputs=[self.panel, *mesh_panels], **private)

    def reset_outputs(self, mesh_panels):
        return [self.reference_id, self.preview, self.upload, self.review, self.download,
                self.panel, self.status, *mesh_panels]

    @staticmethod
    def cleared(mesh_panels):
        return [None, None, None, gr.update(visible=False), gr.update(visible=False, value=None),
                gr.update(visible=True), "Ready for a reference.", *[gr.update(visible=False) for _ in mesh_panels]]
