import logging

from utils.mlflow_utils import suppress_dependency_mismatch_warning


def test_suppresses_only_dependency_mismatch_warning(caplog):
    logger = logging.getLogger('mlflow.utils.requirements_utils')
    suppress_dependency_mismatch_warning()

    with caplog.at_level(logging.WARNING, logger=logger.name):
        logger.warning("Detected one or more mismatches between the model's dependencies and the current Python environment:")
        logger.warning('An unrelated MLflow requirements warning')

    assert 'Detected one or more mismatches' not in caplog.text
    assert 'An unrelated MLflow requirements warning' in caplog.text
