"""Lifecycle management for one in-flight asynchronous checkpoint.

The manager deliberately does not read a model or optimizer itself.  The
checkpoint caller must start an operation which has already made a
training-safe snapshot before returning its waitable.  For DCP this is done by
``save_distributed_checkpoint`` with a blocking CPU stager.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


class AsyncCheckpointError(RuntimeError):
    """Raised when an asynchronous checkpoint or its commit step fails."""


def _waitable_result(waitable):
    upload_completion = getattr(waitable, "upload_completion", None)
    if upload_completion is not None:
        waitable = upload_completion
    result = getattr(waitable, "result", None)
    if callable(result):
        return result()
    wait = getattr(waitable, "wait", None)
    if callable(wait):
        return wait()
    raise TypeError(
        "asynchronous checkpoint starter must return a Future-like object with result() or wait()"
    )


@dataclass
class _PendingCheckpoint:
    label: str
    waitable: Any
    finalize: Callable[[Any], Any]
    settle: Callable[[Any, BaseException | None], Any] | None = None
    cleanup: Callable[[], None] | None = None
    _lock: Lock = field(default_factory=Lock)
    _resolved: bool = False
    _result: Any = None
    _error: BaseException | None = None

    def resolve(self):
        with self._lock:
            if not self._resolved:
                result = None
                error = None
                try:
                    try:
                        result = _waitable_result(self.waitable)
                    except Exception as exc:  # background/I/O failures are cached
                        error = exc
                    if self.settle is not None:
                        try:
                            result = self.settle(result, error)
                            error = None
                        except Exception as exc:
                            error = exc
                    if error is None:
                        try:
                            result = self.finalize(result)
                        except Exception as exc:
                            error = exc
                finally:
                    if self.cleanup is not None:
                        try:
                            self.cleanup()
                        except Exception as exc:
                            if error is None:
                                error = exc
                self._result = result
                self._error = error
                self._resolved = True
            if self._error is not None:
                raise AsyncCheckpointError(
                    f"asynchronous checkpoint failed: {self.label}"
                ) from self._error
            return self._result


class AsyncCheckpointHandle:
    """A handle whose ``result`` includes the final atomic commit."""

    def __init__(self, manager, pending):
        self._manager = manager
        self._pending = pending

    def result(self):
        return self._manager._resolve(self._pending)

    @property
    def label(self):
        return self._pending.label


class AsyncCheckpointManager:
    """Own at most one pending checkpoint and make completion explicit.

    ``submit`` invokes ``start`` on the caller thread.  This is important for
    DCP: its blocking stager finishes the model/optimizer snapshot before
    ``start`` returns, so the training loop may safely update parameters while
    the returned upload future writes in the background.
    """

    def __init__(self):
        self._pending = None
        self._failure = None
        self._closed = False
        self._source_process_group = None
        self._checkpoint_process_group = None
        self._owns_checkpoint_process_group = False

    @property
    def has_pending(self):
        return self._pending is not None

    @property
    def closed(self):
        return self._closed

    def __enter__(self):
        if self._closed:
            raise RuntimeError("asynchronous checkpoint manager is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def _raise_failure(self):
        if self._failure is not None:
            raise self._failure

    def prepare_next(self):
        """Join the prior checkpoint before a new save begins."""
        if self._closed:
            raise RuntimeError("asynchronous checkpoint manager is closed")
        self.join()

    def submit(
        self,
        start,
        *,
        finalize=lambda result: result,
        settle=None,
        cleanup=None,
        label="checkpoint",
    ):
        """Start one snapshot-safe async operation and retain its completion."""
        if not callable(start):
            raise TypeError("asynchronous checkpoint start must be callable")
        if not callable(finalize):
            raise TypeError("asynchronous checkpoint finalize must be callable")
        if settle is not None and not callable(settle):
            raise TypeError("asynchronous checkpoint settle must be callable")
        if cleanup is not None and not callable(cleanup):
            raise TypeError("asynchronous checkpoint cleanup must be callable")
        if not isinstance(label, str) or not label:
            raise ValueError("asynchronous checkpoint label must be non-empty")
        self.prepare_next()
        try:
            waitable = start()
        except BaseException:
            if cleanup is not None:
                cleanup()
            raise
        pending = _PendingCheckpoint(
            label=label,
            waitable=waitable,
            finalize=finalize,
            settle=settle,
            cleanup=cleanup,
        )
        self._pending = pending
        return AsyncCheckpointHandle(self, pending)

    def _resolve(self, pending):
        try:
            result = pending.resolve()
        except AsyncCheckpointError as exc:
            self._failure = exc
            if self._pending is pending:
                self._pending = None
            raise
        if self._pending is pending:
            self._pending = None
        return result

    def join(self):
        """Wait for upload, run commit, and re-raise any background failure."""
        self._raise_failure()
        pending = self._pending
        if pending is None:
            return None
        return self._resolve(pending)

    def process_group_for_async_save(self, process_group=None):
        """Return a CPU-capable group dedicated to DCP background collectives."""
        if self._closed:
            raise RuntimeError("asynchronous checkpoint manager is closed")
        self._raise_failure()

        import torch

        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            return None
        source_group = process_group if process_group is not None else dist.group.WORLD
        if dist.get_world_size(source_group) == 1:
            return process_group
        if self._checkpoint_process_group is not None:
            if source_group is not self._source_process_group:
                raise RuntimeError(
                    "one asynchronous checkpoint manager cannot serve multiple "
                    "source process groups"
                )
            return self._checkpoint_process_group

        ranks = dist.get_process_group_ranks(source_group)
        global_world_size = dist.get_world_size()
        if ranks == list(range(global_world_size)):
            checkpoint_group = dist.new_group(backend="gloo")
        else:
            checkpoint_group = dist.new_group(
                ranks=ranks,
                backend="gloo",
                use_local_synchronization=True,
            )
        self._source_process_group = source_group
        self._checkpoint_process_group = checkpoint_group
        self._owns_checkpoint_process_group = True
        return checkpoint_group

    def _close_process_group(self):
        if not self._owns_checkpoint_process_group:
            return
        checkpoint_group = self._checkpoint_process_group
        self._owns_checkpoint_process_group = False
        self._checkpoint_process_group = None
        self._source_process_group = None

        import torch

        dist = torch.distributed
        if checkpoint_group is not None and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group(checkpoint_group)

    def close(self):
        """Join the final save and release any manager-owned Gloo group."""
        if self._closed:
            self._raise_failure()
            return None
        result = None
        error = None
        try:
            result = self.join()
        except BaseException as exc:
            error = exc
        try:
            self._close_process_group()
        except BaseException as exc:
            if error is None:
                error = exc
        self._closed = True
        if error is not None:
            if self._failure is None:
                self._failure = error
            raise error
        return result
