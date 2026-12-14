import time


def wait(predicate, timeout: float = 10.0, step: float = 0.02):
    """Return the first truthy result of `predicate()`; fail after `timeout` seconds."""
    end = time.monotonic() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.monotonic() >= end:
            raise AssertionError(f"condition not reached within {timeout} s")
        time.sleep(step)
