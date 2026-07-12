import queue
import sys
import threading
import time
import typing


duration = 0.5


def get_interval(text: str) -> float:
    return min(0.015, duration / max(len(text), 1))


def smooth_show(show: typing.Callable[[str], None], message: str) -> None:
    interval = get_interval(message)
    for c in message:
        show(c)
        sys.stdout.flush()
        time.sleep(interval)


def smooth_println(
    show: typing.Callable[[str], None], message: str, end: str = "\n"
) -> None:
    smooth_show(show, message)
    show(end)


def _try_get_script_run_ctx() -> typing.Any:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx()
    except Exception:
        return None


def _try_add_script_run_ctx(thread: threading.Thread, ctx: typing.Any) -> None:
    if ctx is None:
        return
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx
        add_script_run_ctx(thread, ctx)
    except Exception:
        pass


def prefetch_stream(
    generator: typing.Iterator[typing.Iterable[str]],
    maxsize: int = 65535,
) -> typing.Iterator[typing.Iterable[str]]:
    buffer: queue.Queue[typing.Any] = queue.Queue(maxsize=maxsize or 0)
    sentinel = object()
    stop_signal = threading.Event()

    def producer() -> None:
        try:
            for item in generator:
                while True:
                    try:
                        buffer.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_signal.is_set():
                            return
        except Exception as exc:
            while True:
                try:
                    buffer.put(exc, timeout=0.1)
                    break
                except queue.Full:
                    if stop_signal.is_set():
                        return
        finally:
            while True:
                try:
                    buffer.put(sentinel, timeout=0.1)
                    break
                except queue.Full:
                    if stop_signal.is_set():
                        return

    ctx = _try_get_script_run_ctx()
    thread = threading.Thread(target=producer, daemon=True)
    _try_add_script_run_ctx(thread, ctx)
    thread.start()

    try:
        while True:
            item = buffer.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            yield typing.cast(typing.Iterable[str], item)
    finally:
        stop_signal.set()
        close = getattr(generator, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def smooth_generate(
    generator: typing.Iterator[typing.Iterable[str]],
) -> typing.Iterator[str]:
    try:
        while True:
            i = next(generator)
            interval = get_interval(i)
            for c in i:
                yield c
                time.sleep(interval)
    except (StopIteration, GeneratorExit):
        pass
