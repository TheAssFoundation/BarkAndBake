# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""An independently designed Gradio workspace, with model-free callbacks."""

from pathlib import Path

import gradio as gr

from bark_and_bake.controller import Session, SessionController
from bark_and_bake.models import (
    BackendError, ExportRequest, FinishingRequest, GenerationRequest, MaterialRequest, Operation, PaintSettings,
    ShapeSettings,
)
from bark_and_bake.reference import example_reference, key_image
from hy3dpaint.host_memory import MIB, desktop_reserve, estimate_stages, host_sample
from hy3dpaint.residency import status


class MainWindow:
    def __init__(self, controller: SessionController, preferences_key: str, *, dark: bool = True):
        self.controller = controller
        self.cap = controller.backend.capabilities
        self.preferences_key = preferences_key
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
        return result.preview, result.raw, result.report, result.original, result.package, list(result.rays)

    def _run(self, session, request, progress):
        try:
            return self.controller.run(session, request, lambda fraction, detail: progress(fraction, desc=detail))
        except (BackendError, ValueError, OSError) as error:
            raise gr.Error(str(error)) from error

    def _generation_callback(self, op):
        def run(image, name, steps, guidance, seed, octree, chunks, randomize, background, paint_faces,
                paint_steps, automatic, contour, strength, iterations, rays, bark, prompt, front, back, left,
                right, session, progress=gr.Progress()):
            request = GenerationRequest(
                op, None if self.cap.multi_view else image, name or "",
                ShapeSettings(steps, guidance, seed, octree, chunks, randomize, background),
                PaintSettings(paint_faces, paint_steps), automatic, contour, strength, iterations, rays, bark,
                prompt or None, (front, back, left, right) if self.cap.multi_view else (None,) * 4,
            )
            result = self._run(session, request, progress)
            return *self._result(result), result.seed, "Complete · backend worker resources reclaimed."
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
        if not selected or not (selected.raw or (texture and selected.preview)):
            raise gr.Error("Generate or open a suitable saved asset first.")
        response = self._run(
            session, ExportRequest(selected.raw or selected.preview, selected.preview if selected.original else None,
                                    kind, simplify, texture, faces), progress,
        )
        return response.preview, response.export

    @staticmethod
    def _prepare(image):
        try:
            return key_image(image), False, "Reviewed alpha · ready for generation."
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

    def build(self):
        cap = self.cap
        texturing = Operation.TEXTURED in cap.operations
        material_enabled = Operation.MATERIALS in cap.operations
        with gr.Blocks(title="Bark & Bake", analytics_enabled=False, delete_cache=(3600, 86400)) as ui:
            session = gr.State(value=lambda: Session(), delete_callback=self.controller.release)
            preferences = gr.BrowserState([cap.barking, False, False, False], storage_key="bark-bake-workspace-v1",
                                          secret=self.preferences_key)
            gr.Markdown(
                "# Bark & Bake\nReference to mesh · local 3D workspace  \n"
                f"**Backend:** {self.controller.backend.name}", elem_id="brand",
            )
            with gr.Row():
                with gr.Column(scale=4, min_width=325):
                    with gr.Group():
                        image = self._image("Reference", height=265, visible=not cap.multi_view)
                        with gr.Row(visible=cap.multi_view):
                            front, back, left, right = (self._image(label, height=120)
                                                        for label in ("Front", "Rear", "Left", "Right"))
                        prompt = gr.Textbox(label="Text reference", visible=cap.text_reference)
                        key = gr.Button("Prepare alpha / green key", size="sm", visible=not cap.multi_view)
                        example = gr.Button("Load original sample", size="sm", visible=not cap.multi_view)
                        advice = gr.Markdown("Upload a still or choose a reviewed, straight-alpha PNG.")
                    name = gr.Textbox(label="Asset name", placeholder="Name this generation")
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
                            background = gr.Checkbox(True, label="Remove background")
                            randomize = gr.Checkbox(True, label="Randomize seed")
                        with gr.Row():
                            seed = gr.Slider(0, 10_000_000, 1234, step=1, label="Seed")
                            steps = gr.Slider(1, 100, 45, step=1, label="Shape steps")
                        with gr.Row():
                            guidance = gr.Number(5.0, label="Guidance")
                            octree = gr.Slider(16, 512, 256, step=1, label="Extraction resolution")
                        chunks = gr.Slider(1000, 5_000_000, 8000, step=1, label="Decode chunk size")
                        with gr.Row():
                            paint_faces = gr.Slider(1000, 160_000, 160_000, step=1000, label="Paint triangle limit")
                            paint_steps = gr.Slider(1, 60, 23, step=1, label="Texture steps")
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

            pref_controls = [bark, automatic, contour, rays]
            pref_flags = [cap.barking, material_enabled and texturing, cap.contour, cap.ray_comparison]
            ui.load(lambda values: [bool(value) and flag for value, flag in zip(values, pref_flags)],
                    preferences, pref_controls, api_visibility="private", queue=False)
            for checkbox in pref_controls:
                checkbox.input(lambda *values: list(values), pref_controls, preferences,
                               api_visibility="private", queue=False)

            def refresh():
                return (gr.update(choices=self.controller.storage.choices()),
                        gr.update(choices=self.controller.storage.choices(textured_only=True)),
                        gr.update(choices=self.controller.storage.choices(needs_reference=True)))

            reload_targets = [saved, material_asset, finishing_asset]
            reload_saved.click(refresh, outputs=reload_targets, queue=False, api_visibility="private")
            key.click(self._prepare, image, [image, background, advice], api_name="prepare_reference")
            example.click(lambda: (example_reference(), False, "Original workshop robot · reviewed alpha."),
                          outputs=[image, background, advice], api_visibility="private", queue=False)
            generation_inputs = [image, name, steps, guidance, seed, octree, chunks, randomize, background,
                                 paint_faces, paint_steps, automatic, contour, strength, iterations, rays, bark,
                                 prompt, front, back, left, right, session]
            assets = [preview, geometry, report, original, package, ray_files]
            for button, op in ((shape_btn, Operation.SHAPE), (paint_btn, Operation.TEXTURED)):
                button.click(self._generation_callback(op), generation_inputs, [*assets, seed, workflow],
                             api_name=f"generate_{op.value}", concurrency_limit=8).success(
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
                     finishing_file]

            def clear(page, confirmed):
                try:
                    if not self.controller.reset(page, confirm=confirmed):
                        return page, gr.update(visible=True), "Confirm cancellation to reset this page.", *(
                            gr.skip() for _ in empty)
                except BackendError as error:
                    raise gr.Error(str(error)) from error
                self.controller.release(page)
                return Session(), gr.update(visible=False), "Ready for a new generation.", *([None] * len(empty))

            reset_outputs = [session, confirmation, workflow, *empty]
            new.click(lambda page: clear(page, False), session, reset_outputs, queue=False,
                      api_name="new_generation")
            confirm.click(lambda page: clear(page, True), session, reset_outputs, queue=False,
                          api_name="confirm_reset")
            keep.click(lambda: gr.update(visible=False), outputs=confirmation, queue=False, api_visibility="private")
        return ui
