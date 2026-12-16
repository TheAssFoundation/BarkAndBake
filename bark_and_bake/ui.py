# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""An independently designed Gradio workspace, with model-free callbacks."""

from math import isfinite
from pathlib import Path
from time import monotonic

import gradio as gr
from PIL import ImageOps

from bark_and_bake.controller import Session, SessionController
from bark_and_bake.direct3d import BUDGET_MAX, DIRECT3D_BACKEND, desktop_reserve_mib, free_vram_mib, largest_patch_budget
from bark_and_bake.image_ui import ReferenceScreen
from bark_and_bake.model_library import ModelLibrary
from bark_and_bake.models import (
    BackendError, Cancelled, Direct3DSettings, ExportRequest, FinishingRequest, GenerationRequest, MaterialRequest,
    Operation, PaintSettings, ShapeSettings,
)
from bark_and_bake.native_backend import (
    Direct3DProfile, TRELLIS_BACKEND, TRELLIS_DEFAULT_STEPS, TRELLIS_MAX_STEPS, TRELLIS_MIN_STEPS,
)
from bark_and_bake.notifications import notify_generation
from bark_and_bake.reference import key_image
from hy3dpaint.host_memory import MAX_PAINT_FACES, MIB, desktop_reserve, estimate_stages, host_sample
from hy3dpaint.residency import status
from scripts.prepare_reference_key import MatteUnavailable


class MainWindow:
    def __init__(self, controller: SessionController, preferences_key: str, *,
                 dark: bool = True, library: ModelLibrary | None = None, native_choices=None,
                 native_detail_available: bool = False, paint_budget=None):
        self.controller = controller
        self.cap = controller.backend.capabilities
        self.preferences_key = preferences_key
        self.library = library
        self.native_choices = native_choices or {}
        self.native_detail_available = native_detail_available
        self.paint_budget = paint_budget
        self.theme = gr.themes.Soft(primary_hue="orange", secondary_hue="amber", neutral_hue="zinc",
                                    font=["system-ui", "sans-serif"])
        self.css = "" if not dark else """
        :root { color-scheme: dark; }
        :root, .dark {
            --body-background-fill: #161421; --body-text-color: #f9f1e9;
            --background-fill-primary: #211e2b; --background-fill-secondary: #272333;
            --block-background-fill: #211e2b; --block-border-color: #4a3d53;
            --block-label-text-color: #efe3da; --input-background-fill: #181624;
            --body-text-color-subdued: #cebdc4; --border-color-primary: #524359;
            --button-primary-background-fill: #ff944d; --button-primary-text-color: #23172b;
        }
        .gradio-container { max-width: 1480px !important; margin: 0 auto !important; }
        #brand { border-left: 5px solid #ff944d; padding-left: 1rem; margin: .65rem 0 1.15rem; }
        #brand h1 { letter-spacing: -.045em; }
        """

    @staticmethod
    def _image(label, **options):
        return gr.Image(type="pil", format="png", image_mode="RGBA", label=label, **options)

    @staticmethod
    def _result(result):
        evidence = [str(path) for path in result.rays]
        report = result.report
        finish = report.get("geometry_finish", {})
        if finish.get("status") != "closed":
            finish = report.get("dense_geometry", report)
        # A dense mesh is shown through its simplified copy; the download stays the dense file.
        simplified = result.geometry_preview
        preview = result.preview if report.get("previewable", True) else simplified
        geometry = simplified or (result.raw if finish.get("previewable", True) else None)
        return preview, geometry, report, result.original, result.package, evidence, result.raw

    def _run(self, session, request, progress):
        try:
            return self.controller.run(session, request, lambda fraction, detail: progress(fraction, desc=detail))
        except (BackendError, ValueError, OSError) as error:
            raise gr.Error(str(error)) from error

    def _generation_callback(self, op):
        def run(image, name, steps, guidance, seed, octree, chunks, randomize, background, paint_faces,
                paint_steps, automatic, contour, strength, iterations, rays, bark, prompt, front, back, left,
                right, local_model, session, native_steps=None, native_detail=False, d3d_resolution=1024,
                d3d_budget=60_000, d3d_steps=15, d3d_guidance=4.0, d3d_trellis_steps=20, d3d_texture=1024,
                d3d_faces=300_000, d3d_normal=True, d3d_shape=None, d3d_geometry=None, progress=gr.Progress()):
            if self.library is not None and local_model is None:
                raise gr.Error("Choose a backend before generating.")
            direct3d = None
            if local_model == DIRECT3D_BACKEND:
                try:
                    direct3d = Direct3DSettings(
                        int(d3d_resolution), int(d3d_budget), int(d3d_steps), float(d3d_guidance),
                        int(d3d_trellis_steps), int(d3d_texture), 4096, int(d3d_faces), bool(d3d_normal),
                        d3d_shape or None, d3d_geometry)
                except (TypeError, ValueError) as error:
                    raise gr.Error("Check the Direct3D-V3 settings.") from error
            if local_model in self.native_choices:
                request = GenerationRequest(
                    op, image, name or "", ShapeSettings(seed=seed, randomize=randomize, remove_background=False),
                    barking=False, backend=local_model,
                    native_steps=native_steps if local_model == TRELLIS_BACKEND and op == Operation.TEXTURED else None,
                    native_detail=native_detail if local_model == TRELLIS_BACKEND and op == Operation.TEXTURED else False,
                    direct3d=direct3d,
                )
            else:
                request = GenerationRequest(
                    op, None if self.cap.multi_view else image, name or "",
                    ShapeSettings(steps, guidance, seed, octree, chunks, randomize, background),
                    PaintSettings(paint_faces, paint_steps), automatic, contour, strength, iterations, rays, bark,
                    prompt or None, (front, back, left, right) if self.cap.multi_view else (None,) * 4,
                    local_model or None,
                )
            started = monotonic()
            title = request.name.strip() or ("Textured asset" if op == Operation.TEXTURED else "Geometry asset")
            try:
                result = self._run(session, request, progress)
            except gr.Error as error:
                if not isinstance(error.__cause__, Cancelled):
                    notify_generation(title, monotonic() - started, error=str(error.__cause__ or error))
                raise
            notify_generation(title, monotonic() - started, saved=result.original or result.raw)
            status = "Complete · backend worker resources reclaimed."
            if finish := result.report.get("geometry_finish"):
                if finish["status"] == "closed":
                    status += " Closed geometry verified in the Geometry tab."
                else:
                    status += f" Closed geometry unavailable: {finish['reason']}"
            if details := result.report.get("direct3d"):
                limited = [stage for stage in (details.get("geometry") or {}).get("stages", [])
                           if stage.get("budget_limited")]
                if limited:
                    effective = limited[-1].get("effective_resolution")
                    reached = f" to about {effective}³ of detail" if effective else ""
                    status += (f" The patch budget limited the {limited[-1]['resolution']}³ stage{reached}; "
                               "raise it if VRAM allows.")
                if details.get("reused_shape"):
                    status += " Painted the saved shape without regenerating geometry."
                if (details.get("paint") or {}).get("warnings"):
                    status += " The runtime reported a fallback while painting; see Statistics."
            if result.geometry_preview is not None:
                status += " Geometry shows a simplified preview; its download is the dense mesh."
            elif not result.report.get("previewable", True):
                status += " The native GLB is available as a download; it exceeds the interactive preview budget."
            if detail := result.report.get("surface_detail"):
                if detail["status"] != "baked":
                    status += " Surface recovery wasn't confirmed; check Statistics."
                if detail["normal_map"] is None:
                    status += " No normal map was exported."
            return *self._result(result), result.seed, status
        return run

    def _opening(self, asset, session):
        try:
            return self._result(self.controller.select(session, asset))
        except (BackendError, ValueError, OSError) as error:
            raise gr.Error(str(error)) from error

    def _materials(self, asset, uploaded, image, name, session, progress=gr.Progress()):
        response = self._run(session, MaterialRequest(asset, Path(uploaded) if uploaded else None, image, name),
                             progress)
        return response.preview, response.preview, response.package, response.report

    def _finishing(self, asset, inspect, cleanup, session, progress=gr.Progress()):
        response = self._run(session, FinishingRequest(asset, inspect, cleanup), progress)
        return list(response.gallery), response.report, response.export

    def _export(self, kind, simplify, texture, faces, session, progress=gr.Progress()):
        selected = self.controller.result(session)
        if not selected or not (selected.raw or selected.original):
            raise gr.Error("Generate or open a suitable saved asset first.")
        response = self._run(
            session, ExportRequest(selected.raw or selected.original, selected.preview if selected.original else None,
                                    kind, simplify, texture, faces), progress,
        )
        return response.preview, response.export

    @staticmethod
    def _prepare(image):
        try:
            return key_image(image), False, "Reviewed alpha · ready for generation."
        except MatteUnavailable:
            return (ImageOps.exif_transpose(image).convert("RGB"), True,
                    "Ready for generation · background removal runs automatically.")
        except (ValueError, OSError) as error:
            raise gr.Error(str(error)) from error

    @staticmethod
    def _resources():
        try:
            host = host_sample()
            gpu = []
            for counter in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
                total = counter.with_name("mem_info_vram_total")
                if total.is_file():
                    gpu.append(f"{counter.parents[1].name}: {int(counter.read_text()) / MIB:,.0f}"
                               f"/{int(total.read_text()) / MIB:,.0f} MiB")
            pci = " · ".join(gpu) or "No AMDGPU counters exposed"
            return (f"{status()}\n\n"
                    f"**RAM available:** {host.available / MIB:,.0f} MiB · "
                    f"**desktop reserve:** {desktop_reserve(host.total) / MIB:,.0f} MiB  \n"
                    f"**Host swap used:** {host.swap_used / MIB:,.0f} MiB  \n"
                    f"**Graphics-inclusive VRAM:** {pci}  \n"
                    "The backend checks graphics-inclusive VRAM, swap and stage admission before inference.")
        except (OSError, ValueError) as error:
            return f"Resource status unavailable: {error}"

    @staticmethod
    def _estimate(octree, faces, materials):
        estimates = estimate_stages(int(octree), int(faces), 4096, 8, materials)
        return "**Estimated stage peaks:** " + " · ".join(f"{stage} {amount / MIB:,.0f} MiB"
                                                         for stage, amount in estimates.items())

    def _paint_limits(self, model, octree, automatic, faces, accept=False):
        if model in self.native_choices:
            return gr.skip(), gr.skip(), gr.skip(), gr.update(interactive=True)
        ceiling, detail = self.paint_budget(octree, automatic)
        exceeds = bool(ceiling and faces > ceiling)
        if exceeds and not accept:
            detail += f" Your selection of {int(faces):,} is held. Free memory, or explicitly choose the available limit."
        if not ceiling:
            detail += " Textured generation is paused; refresh after freeing memory."
        enabled = bool(ceiling and (not exceeds or accept))
        slider = gr.update(maximum=max(2000, ceiling) if enabled else MAX_PAINT_FACES,
                           interactive=enabled and ceiling > 1000)
        if accept and exceeds:
            slider["value"] = ceiling
        return slider, detail, gr.update(visible=exceeds and not accept), gr.update(interactive=enabled)

    def _model_choices(self):
        mini = "hunyuan3d-2mini/hunyuan3d-dit-v2-mini"
        labels = {"": self.controller.backend.name, mini: "Hunyuan3D-2mini · Hunyuan PBR"}
        trellis = TRELLIS_BACKEND
        choices = [(self.native_choices[trellis].name, trellis)] if trellis in self.native_choices else []
        choices.extend((labels.get(key, label), key) for label, key in self.library.choices())
        choices.extend((profile.name, key) for key, profile in self.native_choices.items() if key != trellis)
        return choices

    @staticmethod
    def _budget_limit(current=60_000):
        """Cap the patch budget at what the free VRAM can hold. ROCm cannot spill into system memory."""
        free = free_vram_mib()
        if free is None:
            return gr.update(maximum=BUDGET_MAX)
        ceiling = largest_patch_budget(free)
        room = (f"{free:,} MiB of VRAM is free right now and {desktop_reserve_mib():,} MiB stays with the desktop")
        if ceiling < 10_000:
            return gr.update(maximum=10_000, value=10_000,
                             info=f"Not enough VRAM for Direct3D-V3 at the moment: {room}. Close GPU-heavy apps "
                                  "and reload the page.")
        return gr.update(
            maximum=ceiling, value=min(int(current or 60_000), ceiling),
            info=f"Surface patches a stage may process; more patches keep more detail. The slider stops at "
                 f"{ceiling:,} because {room}. A subject that needs more is shrunk to fit, and the result says so. "
                 "1536 adds detail over 1024 only with a much higher budget.")

    def _direct3d_shapes(self):
        return [("Generate new geometry", ""), *self.controller.storage.direct3d_shapes()]

    @staticmethod
    def _backend_detail(profile):
        if profile is None:
            return "Hunyuan shape and the configured 4K PBR paint worker."
        if isinstance(profile, Direct3DProfile):
            return profile.detail
        detail = (f"Experimental · {profile.resolution} shape/PBR field, {profile.atlas} atlas. "
                  "Uses provided alpha or removes the background during generation. "
                  "See Statistics for open edges and other mesh checks.")
        if profile.family == "trellis":
            detail += " Blender adds a separate closed mesh in Geometry when validation passes."
        return detail

    @staticmethod
    def _saved_value(component, value):
        default = component.value
        if component.interactive is False:
            return default
        if isinstance(component, gr.Checkbox):
            return value if type(value) is bool else default
        if isinstance(component, (gr.Dropdown, gr.Radio)):
            return next((choice for _, choice in component.choices if choice == value), default)
        if type(value) not in (int, float) or (isinstance(value, float) and not isfinite(value)):
            return default
        if isinstance(component, gr.Slider):
            if not component.minimum <= value <= component.maximum:
                return default
            if component.step >= 1 and value != int(value):
                return default
        return value

    def build(self):
        cap = self.cap
        texturing = Operation.TEXTURED in cap.operations
        material_enabled = Operation.MATERIALS in cap.operations
        trellis_steps = None
        trellis_detail = None
        direct3d_inputs = []
        direct3d_available = self.library is not None and DIRECT3D_BACKEND in self.native_choices
        with gr.Blocks(title="Bark & Bake", analytics_enabled=False, delete_cache=(3600, 86400)) as ui:
            session = gr.State(value=lambda: Session(), delete_callback=self.controller.release)

            def release_page(request: gr.Request):
                # Gradio retains tab state for an hour after its heartbeat
                # disconnects. Cancel the job now, using that tab's state only.
                if request.request is None or not request.session_hash:
                    return
                state = request.request.app.state_holder.session_data.get(request.session_hash)
                if state is not None and (page := state.get(session._id)) is not None:
                    self.controller.release(page)

            ui.unload(release_page)
            preferences = gr.BrowserState({}, storage_key="bark-bake-workspace-v1", secret=self.preferences_key)
            introduction = "# Bark & Bake\nReference to mesh · local 3D workspace"
            if self.library is None:
                introduction += f"  \n**Backend:** {self.controller.backend.name}"
            gr.Markdown(introduction, elem_id="brand")
            reference = ReferenceScreen(self.controller, self.preferences_key) if not cap.multi_view else None
            mesh_panels = []
            if self.library is None:
                local_model = gr.State()
                initial_profile = None
            else:
                choices = self._model_choices()
                default_model = choices[0][1]
                initial_profile = self.native_choices.get(default_model)
                with gr.Group(visible=reference is None) as mesh_backend:
                    gr.Markdown("## Mesh generation")
                    with gr.Row():
                        local_model = gr.Dropdown(choices, value=default_model, label="Backend")
                        reload_models = gr.Button("Refresh models", size="sm", scale=0)
                    model_detail = gr.Markdown(self._backend_detail(initial_profile))
                    with gr.Accordion("Mesh model library", open=False):
                        gr.Textbox(value=str(self.library.root), label="Model library folder", interactive=False)
                        gr.Markdown("Put single-view Hunyuan checkpoint folders (`config.yaml` plus `model.fp16.ckpt`) "
                                    "in the library. For Pixal3D and TRELLIS.2 use the GGUF layouts documented "
                                    "in the model setup guide. Select **Refresh models** after adding files.")
                mesh_panels.append(mesh_backend)

                def refresh_models(selected):
                    choices = self._model_choices()
                    value = selected if any(value == selected for _, value in choices) else None
                    return gr.update(choices=choices, value=value)

                reload_models.click(refresh_models, local_model, local_model, queue=False, api_visibility="private")
            with gr.Row(visible=reference is None) as mesh_panel:
                with gr.Column(scale=4, min_width=325):
                    back_to_reference = gr.Button("Back to Reference Creation", visible=reference is not None)
                    with gr.Group():
                        image = self._image("Accepted reference", height=265, visible=not cap.multi_view,
                                            interactive=reference is None)
                        with gr.Row(visible=cap.multi_view):
                            front, back, left, right = (self._image(label, height=120)
                                                        for label in ("Front", "Rear", "Left", "Right"))
                        prompt = gr.Textbox(label="Text reference",
                                            visible=initial_profile is None and cap.text_reference)
                        key = gr.Button("Prepare alpha / green key", size="sm", visible=not cap.multi_view)
                        advice = gr.Markdown("Upload a still. A straight-alpha PNG is optional.")
                    name = gr.Textbox(label="Asset name", placeholder="Name this generation")
                    if direct3d_available:
                        with gr.Group(visible=default_model == DIRECT3D_BACKEND) as direct3d_options:
                            with gr.Accordion("Direct3D-V3 settings", open=True):
                                with gr.Row():
                                    d3d_resolution = gr.Radio(
                                        [("512", 512), ("1024", 1024), ("1536", 1536)], value=1024,
                                        label="Direct3D-V3 geometry resolution",
                                        info="Each step up runs one more 3 GB stage after the one below it.")
                                    d3d_texture = gr.Radio([("1024", 1024), ("512", 512)], value=1024,
                                                           label="PBR field resolution",
                                                           info="Baked into a 4096 lossless atlas.")
                                d3d_budget = gr.Slider(
                                    10_000, 180_000, 60_000, step=5_000, label="Direct3D-V3 patch budget",
                                    info="Surface patches a stage may process. A subject that needs more is "
                                         "shrunk to fit, and the result says so. 1536 adds detail over 1024 only "
                                         "with a much higher budget. Higher budgets need more VRAM; the model's "
                                         "own default is 180,000.")
                                with gr.Row():
                                    d3d_faces = gr.Slider(50_000, 1_000_000, 300_000, step=50_000,
                                                          label="Textured mesh triangles")
                                    d3d_normal = gr.Checkbox(True, label="Bake a normal map from the dense surface",
                                                             info="Keeps fine geometry visible on the lighter mesh.")
                                with gr.Row():
                                    d3d_steps = gr.Slider(5, 50, 15, step=1, label="Direct3D-V3 steps")
                                    d3d_guidance = gr.Slider(1, 12, 4.0, step=.5, label="Direct3D-V3 guidance")
                                    d3d_trellis_steps = gr.Slider(
                                        TRELLIS_MIN_STEPS, TRELLIS_MAX_STEPS, TRELLIS_DEFAULT_STEPS, step=1,
                                        label="TRELLIS.2 steps", info="For the coarse shell and the PBR pass.")
                                d3d_shape = gr.Dropdown(
                                    self._direct3d_shapes(), value="", label="Reuse a saved Direct3D-V3 shape",
                                    info="Generate textured then paints that geometry from its own saved "
                                         "reference, without generating a new shape.")
                                d3d_geometry = self._image("Geometry reference · optional", height=140)
                                gr.Markdown("A normal map or clay render of the same view can sharpen geometry. "
                                            "Leave it empty to use the accepted reference.")
                        direct3d_inputs = [d3d_resolution, d3d_budget, d3d_steps, d3d_guidance, d3d_trellis_steps,
                                           d3d_texture, d3d_faces, d3d_normal, d3d_shape, d3d_geometry]
                    with gr.Row():
                        shape_btn = gr.Button("Generate shape", interactive=Operation.SHAPE in cap.operations)
                        paint_btn = gr.Button("Generate textured", variant="primary", interactive=texturing)
                    with gr.Row():
                        new = gr.Button("NEW GENERATION")
                        cancel = gr.Button("Cancel this page’s job", variant="stop")
                    with gr.Row(visible=False) as confirmation:
                        confirm = gr.Button("Cancel and reset", variant="stop")
                        keep = gr.Button("Keep working")
                    with gr.Accordion("Advanced settings", open=False):
                        with gr.Row():
                            randomize = gr.Checkbox(True, label="Randomize seed")
                            seed = gr.Slider(0, 10_000_000, 1234, step=1, label="Seed")
                        if TRELLIS_BACKEND in self.native_choices:
                            trellis_steps = gr.Slider(
                                TRELLIS_MIN_STEPS, TRELLIS_MAX_STEPS, TRELLIS_DEFAULT_STEPS,
                                step=1, label="TRELLIS.2 sampling steps",
                                info="For Generate textured. Changes both geometry and material sampling.",
                                visible=initial_profile is self.native_choices[TRELLIS_BACKEND],
                            )
                            if self.native_detail_available:
                                trellis_detail = gr.Checkbox(
                                    False, label="TRELLIS.2 Surface Detail · Experimental",
                                    info="For Generate textured: retain more faces, recover sparse PBR samples, "
                                         "and bake a normal map. Requires 14 GiB of admitted worker RAM.",
                                    visible=initial_profile is self.native_choices[TRELLIS_BACKEND],
                                )
                        with gr.Group(visible=initial_profile is None) as hunyuan_options:
                            with gr.Row():
                                background = gr.Checkbox(True, label="Remove background")
                                steps = gr.Slider(1, 100, 45, step=1, label="Shape steps")
                            with gr.Row():
                                guidance = gr.Number(5.0, label="Guidance")
                                octree = gr.Slider(16, 512, 256, step=1, label="Extraction resolution")
                            chunks = gr.Slider(1000, 5_000_000, 8000, step=1, label="Decode chunk size")
                            with gr.Row():
                                paint_faces = gr.Slider(1000, MAX_PAINT_FACES, MAX_PAINT_FACES, step=1000,
                                                        label="Paint triangle limit")
                                paint_steps = gr.Slider(1, 60, 23, step=1, label="Texture steps",
                                                        info="More steps extend runtime. They don’t increase the working batch size.")
                            if self.paint_budget and texturing:
                                paint_memory = gr.Markdown("Checking live Hunyuan paint limits…")
                                with gr.Row():
                                    refresh_paint = gr.Button("Refresh paint limits", size="sm")
                                    use_paint_limit = gr.Button("Use available triangle limit", size="sm", visible=False)
                            bark = gr.Checkbox(cap.barking, label="Fullscreen barking", interactive=cap.barking)
                            automatic = gr.Checkbox(False, label="Automatic materials · Experimental",
                                                     interactive=material_enabled and texturing)
                            contour = gr.Checkbox(False, label="Contour refinement · Experimental", interactive=cap.contour)
                            rays = gr.Checkbox(False, label="Ray comparison · Experimental", interactive=cap.ray_comparison)
                            with gr.Row():
                                strength = gr.Slider(0, 1, .6, step=.05, label="Contour strength")
                                iterations = gr.Slider(1, 48, 24, step=1, label="Contour iterations")
                            estimate = gr.Button("Estimate worker RAM by stage", size="sm")
                            estimate_status = gr.Markdown()
                            estimate.click(self._estimate, [octree, paint_faces, automatic], estimate_status,
                                           queue=False, api_visibility="private")
                    workflow = gr.Markdown("Ready.")
                    with gr.Accordion("Resource and worker status", open=True):
                        resource_status = gr.Markdown()
                        gr.Timer(2).tick(self._resources, outputs=resource_status, queue=False, api_visibility="private")
                        ui.load(self._resources, outputs=resource_status, queue=False, api_visibility="private")
                with gr.Column(scale=8, min_width=440):
                    with gr.Tabs():
                        with gr.Tab("Appearance"):
                            preview = gr.Model3D(label="Interactive asset preview", height=490,
                                                 clear_color=(.09, .075, .12, 1), interactive=False)
                            with gr.Row():
                                original = gr.DownloadButton(label="Original textured GLB")
                                package = gr.DownloadButton(label="Unreal maps and review masks")
                        with gr.Tab("Geometry"):
                            geometry = gr.Model3D(label="Untextured geometry", height=490,
                                                  clear_color=(.09, .075, .12, 1), interactive=False)
                            geometry_file = gr.DownloadButton(label="Download geometry GLB")
                            ray_files = gr.Files(label="Ray evidence · Experimental", interactive=False)
                        with gr.Tab("Statistics"):
                            report = gr.JSON(label="Generation and resource report")
                        with gr.Tab("Saved assets"):
                            saved = gr.Dropdown(choices=self.controller.storage.choices(), label="Saved asset")
                            reload_saved = gr.Button("Refresh saved assets")
                            open_saved = gr.Button("Open for preview and export")
                        with gr.Tab("Export"):
                            with gr.Row():
                                kind = gr.Dropdown(["glb", "obj", "ply", "stl"], value="glb", label="Format")
                                simplify = gr.Checkbox(False, label="Simplify raw geometry")
                                texture = gr.Checkbox(False, label="Include texture")
                            faces = gr.Slider(100, 160_000, 40_000, step=100, label="Untextured face target")
                            export = gr.Button("Prepare export", interactive=Operation.EXPORT in cap.operations)
                            export_view = gr.Model3D(label="Export preview", height=350, interactive=False)
                            export_file = gr.DownloadButton(label="Download export")
                        with gr.Tab("Material reconstruction · Experimental"):
                            material_asset = gr.Dropdown(choices=self.controller.storage.choices(textured_only=True),
                                                         label="Saved textured asset")
                            material_glb = gr.File(label="Or upload a single-atlas GLB", file_types=[".glb"])
                            material_image = self._image("Reference override", height=200)
                            material_name = gr.Textbox(label="Review name")
                            material_btn = gr.Button("Reconstruct materials", interactive=material_enabled)
                            material_view = gr.Model3D(label="Reconstructed appearance", height=390,
                                                       interactive=False)
                            with gr.Row():
                                material_export = gr.DownloadButton(label="Download reconstructed GLB")
                                material_maps = gr.DownloadButton(label="Unreal maps and masks")
                            material_report = gr.JSON(label="Material review")
                        with gr.Tab("Blender finishing · Beta"):
                            finishing_asset = gr.Dropdown(choices=self.controller.storage.choices(needs_reference=True),
                                                          label="Saved textured asset")
                            inspect = gr.Checkbox(False, label="Inspect in Blender · Beta")
                            clean = gr.Checkbox(False, label="Exact duplicate cleanup · Beta")
                            finishing_btn = gr.Button("Review asset", interactive=Operation.FINISHING in cap.operations)
                            gallery = gr.Gallery(label="Inspection views", columns=3, interactive=False)
                            finishing_report = gr.JSON(label="Finishing report")
                            finishing_file = gr.DownloadButton(label="Accepted corrected GLB")

            if self.library is not None:
                backend_controls = [model_detail, hunyuan_options, prompt]
                trellis_controls = [control for control in (trellis_steps, trellis_detail) if control is not None]
                backend_controls.extend(trellis_controls)
                if direct3d_available:
                    backend_controls.append(direct3d_options)

                def show_backend(selected):
                    profile = self.native_choices.get(selected)
                    updates = [self._backend_detail(profile), gr.update(visible=profile is None),
                               gr.update(visible=profile is None and cap.text_reference)]
                    updates.extend(gr.update(visible=selected == TRELLIS_BACKEND) for _ in trellis_controls)
                    if direct3d_available:
                        updates.append(gr.update(visible=selected == DIRECT3D_BACKEND))
                    return updates

                if direct3d_available:  # Free VRAM changes; measure it again whenever the backend is chosen.
                    local_model.change(self._budget_limit, d3d_budget, d3d_budget, queue=False,
                                       api_visibility="private")
                local_model.change(show_backend, local_model, backend_controls,
                                   queue=False, api_visibility="private")

            pref_controls = {
                "seed": seed, "randomize_seed": randomize, "remove_background": background,
                "shape_steps": steps, "guidance": guidance, "extraction_resolution": octree,
                "decode_chunk_size": chunks, "paint_triangle_limit": paint_faces, "texture_steps": paint_steps,
                "bark": bark, "automatic": automatic, "contour": contour, "rays": rays,
                "contour_strength": strength, "contour_iterations": iterations,
                "export_format": kind, "simplify_export": simplify, "export_texture": texture, "export_faces": faces,
            }
            if self.library is not None:
                pref_controls["backend"] = local_model
            if trellis_steps is not None:
                pref_controls["trellis_steps"] = trellis_steps
            if trellis_detail is not None:
                pref_controls["trellis_detail"] = trellis_detail
            if direct3d_available:
                pref_controls.update(
                    direct3d_resolution=d3d_resolution, direct3d_patch_budget=d3d_budget, direct3d_steps=d3d_steps,
                    direct3d_guidance=d3d_guidance, direct3d_trellis_steps=d3d_trellis_steps,
                    direct3d_texture_resolution=d3d_texture, direct3d_faces=d3d_faces,
                    direct3d_normal_map=d3d_normal)

            def restore_settings(saved_settings):
                if isinstance(saved_settings, list):
                    saved_settings = dict(zip(("bark", "automatic", "contour", "rays"), saved_settings))
                if not isinstance(saved_settings, dict):
                    saved_settings = {}
                values = {component: self._saved_value(component, saved_settings.get(name))
                          for name, component in pref_controls.items()}
                if self.library is not None:
                    choices = self._model_choices()
                    selected = saved_settings.get("backend")
                    if not any(choice == selected for _, choice in choices):
                        selected = choices[0][1]
                    values[local_model] = gr.update(choices=choices, value=selected)
                return values

            restored = ui.load(restore_settings, preferences, list(pref_controls.values()), api_visibility="private",
                               queue=False, show_progress="hidden")
            if direct3d_available:  # A remembered budget may be more than the VRAM free today.
                restored.then(self._budget_limit, d3d_budget, d3d_budget, queue=False, api_visibility="private",
                              show_progress="hidden")
            gr.on([component.input for component in pref_controls.values()], lambda **settings: settings,
                  inputs_kwargs=pref_controls, outputs=preferences, queue=False, api_visibility="private",
                  show_progress="hidden", trigger_mode="always_last")
            if self.paint_budget and texturing:
                budget_inputs = [local_model, octree, automatic, paint_faces]
                budget_outputs = [paint_faces, paint_memory, use_paint_limit, paint_btn]
                ui_options = dict(queue=False, api_visibility="private", show_progress="hidden")
                restored.then(self._paint_limits, budget_inputs, budget_outputs, **ui_options)
                budget_events = [refresh_paint.click, octree.release, automatic.input]
                if self.library is not None:
                    budget_events.append(local_model.change)
                gr.on(budget_events, self._paint_limits, budget_inputs, budget_outputs, **ui_options)
                accepted = use_paint_limit.click(lambda *values: self._paint_limits(*values, accept=True),
                                                 budget_inputs, budget_outputs, **ui_options)
                accepted.then(lambda **settings: settings, inputs_kwargs=pref_controls, outputs=preferences,
                              **ui_options)

            def refresh():
                updates = [gr.update(choices=self.controller.storage.choices()),
                           gr.update(choices=self.controller.storage.choices(textured_only=True)),
                           gr.update(choices=self.controller.storage.choices(needs_reference=True))]
                if direct3d_available:
                    updates.append(gr.update(choices=self._direct3d_shapes()))
                return updates

            reload_targets = [saved, material_asset, finishing_asset]
            if direct3d_available:
                reload_targets.append(d3d_shape)
            reload_saved.click(refresh, outputs=reload_targets, queue=False, api_visibility="private")
            def prepare_reference(source, page):
                current, identity, accepted = self.controller.reference(page)
                if current and not accepted:
                    raise gr.Error("Accept the reference before preparing its background.")
                result = self._prepare(current.image() if current else source)
                try:
                    self.controller.prepare_reference(page, result[0], identity)
                except (BackendError, ValueError, OSError) as error:
                    raise gr.Error(str(error)) from error
                return result

            key.click(prepare_reference, [image, session], [image, background, advice], api_name="prepare_reference")
            generation_inputs = [image, name, steps, guidance, seed, octree, chunks, randomize, background,
                                 paint_faces, paint_steps, automatic, contour, strength, iterations, rays, bark,
                                 prompt, front, back, left, right, local_model, session]
            assets = [preview, geometry, report, original, package, ray_files, geometry_file]
            for button, op in ((shape_btn, Operation.SHAPE), (paint_btn, Operation.TEXTURED)):
                inputs = generation_inputs
                if op == Operation.TEXTURED and trellis_steps is not None:
                    inputs = [*inputs, trellis_steps]
                    if trellis_detail is not None:
                        inputs.append(trellis_detail)
                if direct3d_inputs:
                    # Inputs are positional: hold the places of the two TRELLIS.2 controls this button lacks.
                    holders = [gr.State(), gr.State(False)][len(inputs) - len(generation_inputs):]
                    inputs = [*inputs, *holders, *direct3d_inputs]
                button.click(self._generation_callback(op), inputs, [*assets, seed, workflow],
                              api_name=f"generate_{op.value}", concurrency_limit=8).then(
                                 refresh, outputs=reload_targets, queue=False, api_visibility="private",
                             )
            open_saved.click(self._opening, [saved, session], assets, api_name="open_saved")
            material_btn.click(self._materials, [material_asset, material_glb, material_image, material_name, session],
                               [material_view, material_export, material_maps, material_report],
                               api_name="reconstruct_materials")
            finishing_btn.click(self._finishing, [finishing_asset, inspect, clean, session],
                                [gallery, finishing_report, finishing_file], api_name="review_blender_finishing")
            export.click(self._export, [kind, simplify, texture, faces, session], [export_view, export_file],
                         api_name="transform_export")
            cancel.click(self.controller.cancel, session, workflow, queue=False, api_name="cancel_current")

            empty = [image, name, prompt, front, back, left, right, *assets, export_view, export_file,
                      material_view, material_export, material_maps, material_report, gallery, finishing_report,
                      finishing_file, *direct3d_inputs[-2:]]
            mesh_panels.append(mesh_panel)
            reference_reset = reference.reset_outputs(mesh_panels) if reference else []

            def clear(page, confirmed):
                try:
                    if not self.controller.reset(page, confirm=confirmed):
                        return page, gr.update(visible=True), "Confirm cancellation to reset this page.", *(
                            gr.skip() for _ in [*empty, *reference_reset])
                except BackendError as error:
                    raise gr.Error(str(error)) from error
                self.controller.release(page)
                cleared = reference.cleared(mesh_panels) if reference else []
                blank = [None] * len(empty)
                if direct3d_inputs:
                    blank[-2] = ""  # The reuse picker goes back to "Generate new geometry".
                return Session(), gr.update(visible=False), "Ready for a new generation.", *blank, *cleared

            reset_outputs = [session, confirmation, workflow, *empty, *reference_reset]
            new.click(lambda page: clear(page, False), session, reset_outputs, queue=False, api_name="new_generation")
            confirm.click(lambda page: clear(page, True), session, reset_outputs, queue=False, api_name="confirm_reset")
            keep.click(lambda: gr.update(visible=False), outputs=confirmation, queue=False, api_visibility="private")
            if reference:
                reference.wire(ui, session, image, mesh_panels, back_to_reference)
        return ui
