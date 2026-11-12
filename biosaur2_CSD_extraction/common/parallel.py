"""Parallel execution of pipeline stages in a process pool.

Author:
    Ayla Schröder
"""

from concurrent.futures import ProcessPoolExecutor, as_completed

from .constants import logger, setup_logging


def run_parallel(
    fn, items: list, stage: str, log_level: int, max_workers: int | None = None, results: dict | None = None
) -> int:
    """Apply *fn* to every item in a process pool and log the outcome per item.

    Exceptions raised in a worker are logged as warnings (with the offending item) instead of being silently
    dropped, and do not stop the remaining items.

    Args:
        fn: Callable taking a single item (use :func:`functools.partial` for further arguments).
        items: Items to process, usually file paths.
        stage: Short name of the pipeline stage, used as log prefix.
        log_level: Logging level passed to :func:`setup_logging` in each worker process.
        max_workers: Maximum number of worker processes. Defaults to ``None`` (= number of CPUs).
        results: If given, filled in-place w/ item -> return value of *fn* for all succeeded items (items need to be
            hashable). Defaults to ``None``.

    Returns:
        Number of items for which *fn* failed.
    """
    logger.info(f"[{stage}] {len(items)} files to process")
    if not items:
        return 0

    n_failed = 0
    with ProcessPoolExecutor(max_workers=max_workers, initializer=setup_logging, initargs=(log_level,)) as executor:
        futures = {executor.submit(fn, item): item for item in items}
        for future in as_completed(futures):
            exc = future.exception()
            if exc is None:
                logger.info(f"[{stage}] done: {futures[future]}")
                if results is not None:
                    results[futures[future]] = future.result()
            else:
                n_failed += 1
                logger.warning(f"[{stage}] failed: {futures[future]} ({type(exc).__name__}: {exc})")

    logger.info(f"[{stage}] finished: {len(items) - n_failed} succeeded, {n_failed} failed")
    return n_failed
