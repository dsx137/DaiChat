import sys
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


def smooth_generate(
    generator: typing.Generator[typing.Iterable[str], None, None],
) -> typing.Generator[str, None, None]:
    try:
        while True:
            i = next(generator)
            interval = get_interval(i)
            for c in i:
                yield c
                time.sleep(interval)
    except (StopIteration, GeneratorExit):
        pass
