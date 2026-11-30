import os
import subprocess
import sys
from pathlib import Path


def test_import_does_not_configure_root_logging(tmp_path: Path) -> None:
    code = """
import logging
from pathlib import Path
handler = logging.StreamHandler()
root = logging.getLogger()
root.addHandler(handler)
root.setLevel(logging.WARNING)
import moda
assert root.handlers == [handler]
assert root.level == logging.WARNING
assert not Path('logs').exists()
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, check=True, env=os.environ.copy()
    )


def test_typed_and_yaml_logging_configuration(tmp_path: Path) -> None:
    code = """
import logging
from pathlib import Path
from moda import LoggingConfig, setup_logging
setup_logging(LoggingConfig(level='DEBUG', console=False, log_file='nested/app.log', error_file='errors.log'))
logging.getLogger('moda.test').debug('typed message')
logging.getLogger('moda.test').error('error message')
assert 'typed message' in Path('nested/app.log').read_text()
assert 'error message' in Path('errors.log').read_text()
setup_logging(config_path=Path('logging.yaml'))
logging.getLogger('moda.test').warning('yaml message')
assert 'yaml message' in Path('yaml.log').read_text()
"""
    (tmp_path / "logging.yaml").write_text(
        "version: 1\ndisable_existing_loggers: false\nhandlers:\n  file:\n    class: logging.FileHandler\n"
        "    filename: yaml.log\nroot:\n  level: WARNING\n  handlers: [file]\n",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, check=True, env=os.environ.copy()
    )


def test_typed_and_case_logging_leave_application_logging_alone(tmp_path: Path) -> None:
    code = """
import logging
from pathlib import Path
from moda import LoggingConfig, setup_logging
from moda.logging_wrapper import case_logging
root = logging.getLogger()
application_handler = logging.StreamHandler()
root.addHandler(application_handler)
root.setLevel(logging.WARNING)
setup_logging(LoggingConfig(level='INFO', console=False))
assert root.handlers == [application_handler]
assert root.level == logging.WARNING
package_logger = logging.getLogger('moda')
existing_handlers = package_logger.handlers[:]
with case_logging(Path('.')):
    logging.getLogger('moda.test').info('case message')
    logging.getLogger('other_application').warning('unrelated message')
assert package_logger.handlers == existing_handlers
text = Path('app.log').read_text()
assert 'case message' in text
assert 'unrelated message' not in text
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


def test_reconfiguration_and_case_cleanup(tmp_path: Path) -> None:
    code = """
import logging
from pathlib import Path
from moda import LoggingConfig, setup_logging
from moda.logging_wrapper import case_logging
logger = logging.getLogger('moda')
external_handler = logging.NullHandler()
logger.addHandler(external_handler)
config = LoggingConfig(level='INFO', console=False, log_file='application.log')
setup_logging(config)
setup_logging(config)
assert external_handler in logger.handlers
logger.info('once')
assert Path('application.log').read_text().count('once') == 1
before = logger.handlers[:]
try:
    with case_logging(Path('.')):
        raise RuntimeError('failed')
except RuntimeError:
    pass
assert logger.handlers == before
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
