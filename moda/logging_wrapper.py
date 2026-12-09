# Source - https://stackoverflow.com/a
# Posted by HanSooloo, modified by community. See post 'Timeline' for change history
# Retrieved 2025-12-16, License - CC BY-SA 4.0
import logging
import logging.config
import pathlib
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import yaml


def logwrap[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    return fn


@dataclass
class LoggingConfig:
    """Optional settings for the moda logger.

    >>> from moda import LoggingConfig
    >>> settings = LoggingConfig(level="DEBUG", log_file="logs/app.log")
    >>> settings.level
    'DEBUG'
    """

    level: int | str = "INFO"
    console: bool = True
    log_file: str | pathlib.Path | None = None
    error_file: str | pathlib.Path | None = None
    file_mode: Literal["a", "w"] = "a"


_configured_handlers: list[logging.Handler] = []
_previous_settings: tuple[int, bool] | None = None


def setup_logging(
    config: LoggingConfig | str | pathlib.Path | None = None,
    *,
    config_path: str | pathlib.Path | None = None,
) -> None:
    global _previous_settings

    if config_path is not None:
        if config is not None:
            raise ValueError("Specify either config or config_path, not both")
        config = config_path
    if isinstance(config, (str, pathlib.Path)):
        _remove_configured_handlers()
        if _previous_settings is not None:
            logger = logging.getLogger("moda")
            logger.setLevel(_previous_settings[0])
            logger.propagate = _previous_settings[1]
            _previous_settings = None
        _configure_logging(pathlib.Path(config).expanduser())
        return

    settings = config if config is not None else LoggingConfig()
    logger = logging.getLogger("moda")
    if _previous_settings is None:
        _previous_settings = (logger.level, logger.propagate)
    _remove_configured_handlers()
    logger.setLevel(settings.level)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    if settings.console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(settings.level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        _configured_handlers.append(console_handler)
    for filename, level in (
        (settings.log_file, settings.level),
        (settings.error_file, "ERROR"),
    ):
        if filename is not None:
            path = pathlib.Path(filename).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(
                path, mode=settings.file_mode, encoding="utf-8"
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            _configured_handlers.append(file_handler)


def _remove_configured_handlers() -> None:
    logger = logging.getLogger("moda")
    for handler in _configured_handlers:
        logger.removeHandler(handler)
        handler.close()
    _configured_handlers.clear()


def _configure_logging(config_path: pathlib.Path) -> None:
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    for handler in config.get("handlers", {}).values():
        filename = handler.get("filename")
        if filename:
            path = pathlib.Path(filename).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            handler["filename"] = str(path)

    logging.config.dictConfig(config)


@contextmanager
def case_logging(case_path: pathlib.Path) -> Iterator[None]:
    logger = logging.getLogger("moda")
    handler = logging.FileHandler(case_path / "app.log", mode="a", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
