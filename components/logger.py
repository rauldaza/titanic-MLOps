import logging
import logging.config

logger = logging.getLogger(__name__)

def configure_logging(log_config):
    logging.config.dictConfig(log_config)

if __name__ == '__main__':
    import yaml

    with open('configs/log_config.yaml', 'r') as file:
        log_config = yaml.safe_load(file)

    configure_logging(log_config['logging'])
    
    
    logger.debug('Debug message')
    logger.info('Info message')
    logger.warning('Warning message')
    logger.error('Error message')
    logger.critical('Critical message')