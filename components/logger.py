import logging

def configure_logging(project_config):
    log_level = project_config.get('LOG_LEVEL', None) 

    if log_level is None:
        raise KeyError('project config is missing LOG_LEVEL key')

    root_logger = logging.getLogger()

    logging_number = getattr(logging, log_level.upper(), None)

    if logging_number is None:
        raise ValueError(f'Invalid log level: {log_level}')

    root_logger.setLevel(logging_number)

    if root_logger.handlers:
        return

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging_number)

    formatter = logging.Formatter('%(asctime)s | %(filename)s | line %(lineno)s | %(levelname)s : %(message)s')
    console_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)

if __name__ == '__main__':
    import yaml

    with open('configs/project_configs.yaml', 'r') as file:
        project_config = yaml.safe_load(file)

    configure_logging(project_config)
    
    logging.debug('Debug message')
    logging.info('Info message')
    logging.warning('Warning message')
    logging.error('Error message')
    logging.critical('Critical message')