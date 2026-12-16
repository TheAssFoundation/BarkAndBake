# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""One session lifecycle owner; the backend's supervisor owns heavyweight admission."""

from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
from io import BytesIO
from tempfile import NamedTemporaryFile
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4

from PIL import Image

from bark_and_bake.backends import Backend, Progress
from bark_and_bake.image_backend import Reference, normalize
from bark_and_bake.models import BackendError, Cancelled, GenerationRequest, Request, Result
from bark_and_bake.storage import AssetStorage
from hy3dpaint.residency import write_json


@dataclass
class Session:
    token: str = field(default_factory=lambda: uuid4().hex)
    closed: bool = False


@dataclass
class Pending:
    job: str = field(default_factory=lambda: uuid4().hex)
    cancel: Event = field(default_factory=Event)
    complete: Event = field(default_factory=Event)
    settled: bool = True


class Workflow(str, Enum):
    CREATION = "reference creation"
    IMAGE = "image generation"
    REVIEW = "reference review"
    ACCEPTED = "accepted reference"
    MESH = "mesh generation"
    COMPLETE = "completed asset"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Page:
    pending: Pending | None = None
    confirmation: str | None = None
    result: Result | None = None
    blocked: bool = False
    closed: bool = False
    workflow: Workflow = Workflow.CREATION
    reference: Reference | None = None
    reference_id: str | None = None
    accepted: bool = False
    prepared: Image.Image | None = None


class SessionController:
    def __init__(self, backend: Backend, storage: AssetStorage, image_worker=None):
        self.backend = backend
        self.storage = storage
        self.image_worker = image_worker
        self._lock = Lock()
        self._pages: dict[str, Page] = {}
        self._closing = False

    def _page(self, session: Session) -> Page:
        if session.closed:
            return Page(closed=True)
        return self._pages.setdefault(session.token, Page())

    def _recheck_cleanup(self, page: Page):
        if not page.blocked:
            return
        recover = (lambda: self.image_worker.jobs.recover(startup=False)) if self.image_worker else (
            getattr(self.backend, "recover_worker", None))
        if not recover:
            raise BackendError("Worker cleanup is unverified; this page's previous worker has not been reclaimed.",
                               settled=False)
        if warning := recover():
            raise BackendError(warning, settled=False)
        page.blocked = False

    def result(self, session: Session) -> Result | None:
        with self._lock:
            return self._page(session).result

    def _idle(self, page):
        if self._closing or page.closed:
            raise BackendError("This page is closed.")
        if page.pending:
            raise BackendError("This page already has a queued or running job.")

    def reference(self, session):
        with self._lock:
            page = self._page(session)
            return page.reference, page.reference_id, page.accepted

    @staticmethod
    def _stage(page, reference, accepted):
        page.reference = reference
        page.reference_id = uuid4().hex
        page.prepared = None
        page.accepted = accepted
        page.workflow = Workflow.ACCEPTED if accepted else Workflow.REVIEW
        return reference, page.reference_id, accepted

    def import_reference(self, session, image):
        image = normalize(image)
        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
        reference = Reference(data, {"source": "imported", "native_resolution": list(image.size),
                                     "sha256": hashlib.sha256(data).hexdigest()})
        with self._lock:
            page = self._page(session)
            self._idle(page)
            return self._stage(page, reference, accepted=True)

    def accept_reference(self, session, reference_id):
        with self._lock:
            page = self._page(session)
            self._idle(page)
            self._recheck_cleanup(page)
            if not page.reference or page.reference_id != reference_id:
                raise BackendError("Review the current image before accepting it.")
            page.accepted = True
            page.workflow = Workflow.ACCEPTED
            return page.prepared.copy() if page.prepared is not None else page.reference.image()

    def prepare_reference(self, session, image, reference_id):
        image = normalize(image)
        with self._lock:
            page = self._page(session)
            self._idle(page)
            if page.reference_id != reference_id:
                raise BackendError("The reference changed during preparation. Review the new image and try again.")
            if page.reference and not page.accepted:
                raise BackendError("Accept the reference before preparing its background.")
            if page.reference:
                page.prepared = image

    def save_reference(self, session, reference_id):
        with self._lock:
            page = self._page(session)
            if not page.reference or page.reference_id != reference_id:
                raise BackendError("There is no matching reference to save.")
            reference = page.reference
        directory = self.storage.root / "reference-images"
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.resolve() != directory:
            raise BackendError("The reference save folder must be inside the asset store.")
        target = directory / f"{reference_id}.png"
        with NamedTemporaryFile(dir=directory) as temporary:
            temporary.write(reference.png)
            temporary.flush()
            try:
                target.hardlink_to(temporary.name)
            except FileExistsError:
                pass
        return str(target)

    def generate_image(self, session, key, settings, source, progress):
        if self.image_worker is None:
            raise BackendError("No local image worker is configured.")
        with self._lock:
            page = self._page(session)
            self._idle(page)
            self._recheck_cleanup(page)
            pending = page.pending = Pending()
            page.workflow = Workflow.IMAGE
        try:
            reference = self.image_worker.run(key, settings, source, pending.cancel, progress)
            with self._lock:
                if page.closed or pending.cancel.is_set():
                    raise Cancelled("Cancelled before publishing the replacement reference.")
                return self._stage(page, reference, accepted=False)
        except BackendError as error:
            pending.settled = error.settled
            with self._lock:
                page.workflow = Workflow.CANCELLED if isinstance(error, Cancelled) else Workflow.FAILED
            raise
        finally:
            with self._lock:
                self._finish(page, pending)

    @staticmethod
    def _finish(page, pending):
        page.blocked = not pending.settled
        page.pending = None
        pending.complete.set()

    def select(self, session: Session, asset: str) -> Result:
        result = self.storage.open(asset)
        with self._lock:
            page = self._page(session)
            if page.pending or page.closed or self._closing:
                raise BackendError("Wait for this page's job before selecting another asset.")
            page.result = result
        return result

    def run(self, session: Session, request: Request, progress: Progress) -> Result:
        provenance = None
        with self._lock:
            page = self._page(session)
            self._idle(page)
            self._recheck_cleanup(page)
            reusing = isinstance(request, GenerationRequest) and request.direct3d and request.direct3d.reuse_shape
            if isinstance(request, GenerationRequest) and page.reference and not reusing:
                if not page.accepted:
                    raise BackendError("Accept the reviewed reference before starting mesh generation.")
                image = page.prepared.copy() if page.prepared is not None else page.reference.image()
                request = replace(request, image=image)
                provenance = {**page.reference.metadata, "prepared": page.prepared is not None}
            self.backend.capabilities.require(request)
            page.workflow = Workflow.MESH
            pending = Pending()
            page.pending = pending
        try:
            result = self.backend.run(request, pending.cancel, progress)
            with self._lock:
                if page.closed:
                    raise Cancelled("The page was reset before this result could be displayed.")
                if result.raw is not None or result.original is not None:
                    if provenance:
                        path = self.storage.owned_file(result.original or result.raw)
                        write_json(path.parent / "reference_provenance.json", provenance)
                        result.report["reference_provenance"] = provenance
                    page.result = result
                page.workflow = Workflow.COMPLETE
            return result
        except BackendError as error:
            pending.settled = error.settled
            with self._lock:
                page.workflow = Workflow.CANCELLED if isinstance(error, Cancelled) else Workflow.FAILED
            raise
        finally:
            with self._lock:
                self._finish(page, pending)

    def cancel(self, session: Session) -> str:
        with self._lock:
            pending = self._page(session).pending
            if pending is None:
                return "This page has no queued or active job."
            pending.cancel.set()
        return "Cancellation requested. Waiting for verified worker cleanup."

    def reset(self, session: Session, *, confirm: bool = False) -> bool:
        with self._lock:
            page = self._page(session)
            self._recheck_cleanup(page)
            pending = page.pending
            if pending and (not confirm or page.confirmation != pending.job):
                page.confirmation = pending.job
                return False
            page.closed = True
            session.closed = True
            if pending:
                pending.cancel.set()
        if pending and (not pending.complete.wait(45) or not pending.settled):
            raise BackendError("The worker has not released its resources; reset is unavailable.", settled=False)
        return True

    def release(self, session: Session) -> None:
        with self._lock:
            session.closed = True
            page = self._pages.pop(session.token, None)
            if page:
                page.closed = True
                if page.pending:
                    page.pending.cancel.set()

    def close(self) -> None:
        with self._lock:
            self._closing = True
            pending = [page.pending for page in self._pages.values() if page.pending]
            for item in pending:
                item.cancel.set()
        for item in pending:
            item.complete.wait(5)
