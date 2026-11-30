# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""One session lifecycle owner; the backend's supervisor owns heavyweight admission."""

from dataclasses import dataclass, field
from threading import Event, Lock
from uuid import uuid4

from bark_and_bake.backends import Backend, Progress
from bark_and_bake.models import BackendError, Cancelled, Request, Result
from bark_and_bake.storage import AssetStorage


@dataclass
class Session:
    token: str = field(default_factory=lambda: uuid4().hex)


@dataclass
class Pending:
    job: str = field(default_factory=lambda: uuid4().hex)
    cancel: Event = field(default_factory=Event)
    complete: Event = field(default_factory=Event)
    settled: bool = True


@dataclass
class Page:
    pending: Pending | None = None
    confirmation: str | None = None
    result: Result | None = None
    blocked: bool = False
    closed: bool = False


class SessionController:
    def __init__(self, backend: Backend, storage: AssetStorage):
        self.backend = backend
        self.storage = storage
        self._lock = Lock()
        self._pages: dict[str, Page] = {}
        self._closing = False

    def _page(self, session: Session) -> Page:
        return self._pages.setdefault(session.token, Page())

    def result(self, session: Session) -> Result | None:
        with self._lock:
            return self._page(session).result

    def select(self, session: Session, asset: str) -> Result:
        result = self.storage.open(asset)
        with self._lock:
            page = self._page(session)
            if page.pending or page.closed or self._closing:
                raise BackendError("Wait for this page's job before selecting another asset.")
            page.result = result
        return result

    def run(self, session: Session, request: Request, progress: Progress) -> Result:
        self.backend.capabilities.require(request)
        with self._lock:
            page = self._page(session)
            if self._closing or page.closed or page.blocked:
                raise BackendError("This page is closed or its previous worker has not been reclaimed.")
            if page.pending:
                raise BackendError("This page already has a queued or running job.")
            pending = Pending()
            page.pending = pending
        try:
            result = self.backend.run(request, pending.cancel, progress)
            with self._lock:
                if page.closed:
                    raise Cancelled("The page was reset before this result could be displayed.")
                if result.raw is not None:
                    page.result = result
            return result
        except BackendError as error:
            pending.settled = error.settled
            raise
        finally:
            with self._lock:
                page.blocked = not pending.settled
                page.pending = None
                pending.complete.set()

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
            if page.blocked:
                raise BackendError("Worker cleanup has not been verified. Check the supervisor before resetting.")
            pending = page.pending
            if pending and (not confirm or page.confirmation != pending.job):
                page.confirmation = pending.job
                return False
            page.closed = True
            if pending:
                pending.cancel.set()
        if pending and (not pending.complete.wait(45) or not pending.settled):
            raise BackendError("The worker has not released its resources; reset is unavailable.", settled=False)
        return True

    def release(self, session: Session) -> None:
        with self._lock:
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
