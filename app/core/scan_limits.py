from time import monotonic


class ScanLimitExceeded(Exception):
    pass


class ScanTimedOut(Exception):
    pass


def remaining_time(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise ScanTimedOut("Repository scan timed out")
    return remaining
