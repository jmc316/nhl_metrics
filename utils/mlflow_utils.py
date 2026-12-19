import logging


class _DependencyMismatchFilter(logging.Filter):
    _message_prefix = "Detected one or more mismatches between the model's dependencies and the current Python environment:"

    def filter(self, record):
        return not record.getMessage().startswith(self._message_prefix)


def suppress_dependency_mismatch_warning():
    logger = logging.getLogger('mlflow.utils.requirements_utils')
    if not any(isinstance(existing, _DependencyMismatchFilter) for existing in logger.filters):
        logger.addFilter(_DependencyMismatchFilter())
