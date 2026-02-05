import time
import typing
from dataclasses import dataclass

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 1.0


@dataclass(frozen=True)
class RetryContext:
    attempt: int
    next_attempt: int
    remaining: int
    backoff: float
    exception: Exception


def retry(
    action: typing.Callable[[], typing.Any],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    on_retry: typing.Optional[typing.Callable[[RetryContext], None]] = None,
    sleep: typing.Callable[[float], None] = time.sleep,
) -> typing.Any:
    max_retries = max(max_retries, 0)
    retry_delay = max(retry_delay, 0.0)

    attempt = 0
    while True:
        attempt += 1
        try:
            return action()
        except GeneratorExit:
            raise
        except Exception as exc:
            retries_done = attempt - 1
            if retries_done >= max_retries:
                raise
            backoff = retry_delay * attempt
            context = RetryContext(
                attempt=attempt,
                next_attempt=attempt + 1,
                remaining=max_retries - retries_done,
                backoff=backoff,
                exception=exc,
            )
            if on_retry:
                on_retry(context)
            if backoff:
                sleep(backoff)
