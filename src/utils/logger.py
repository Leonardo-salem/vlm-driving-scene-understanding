import os
import logging
from typing import Optional

def setup_logger(
    log_dir: str,
    name: str,
    log_filename: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logger with file and console handlers.
    
    Args:
        log_dir: Directory to save log file.
        name: Logger name.
        log_filename: Log file name. If None, defaults to {name}.log.
        level: Logging level.
        
    Returns:
        Logger instance.
    """
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Set log filename
    if log_filename is None:
        log_filename = f"{name}.log"
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicate logs
    if logger.handlers:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Create file handler
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename))
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


class TensorboardLogger:
    """
    Wrapper for TensorBoard SummaryWriter with additional utilities.
    """
    
    def __init__(self, log_dir: str) -> None:
        """
        Initialize TensorboardLogger.
        
        Args:
            log_dir: Directory to save tensorboard logs.
        """
        from torch.utils.tensorboard import SummaryWriter
        
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.step = 0
    
    def update_step(self, step: int) -> None:
        """
        Update global step.
        
        Args:
            step: Global step.
        """
        self.step = step
    
    def log_scalar(self, tag: str, value: float, step: Optional[int] = None) -> None:
        """
        Log scalar value.
        
        Args:
            tag: Data identifier.
            value: Value to log.
            step: Global step. If None, uses self.step.
        """
        self.writer.add_scalar(tag, value, step if step is not None else self.step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: Optional[int] = None) -> None:
        """
        Log multiple scalars.
        
        Args:
            main_tag: Main tag for these data.
            tag_scalar_dict: Dictionary of tag -> scalar value.
            step: Global step. If None, uses self.step.
        """
        self.writer.add_scalars(main_tag, tag_scalar_dict, step if step is not None else self.step)
    
    def log_image(self, tag: str, img_tensor, step: Optional[int] = None) -> None:
        """
        Log image.
        
        Args:
            tag: Data identifier.
            img_tensor: Image tensor.
            step: Global step. If None, uses self.step.
        """
        self.writer.add_image(tag, img_tensor, step if step is not None else self.step)
    
    def log_histogram(self, tag: str, values, step: Optional[int] = None) -> None:
        """
        Log histogram.
        
        Args:
            tag: Data identifier.
            values: Values to build histogram.
            step: Global step. If None, uses self.step.
        """
        self.writer.add_histogram(tag, values, step if step is not None else self.step)
    
    def log_text(self, tag: str, text_string: str, step: Optional[int] = None) -> None:
        """
        Log text.
        
        Args:
            tag: Data identifier.
            text_string: Text to log.
            step: Global step. If None, uses self.step.
        """
        self.writer.add_text(tag, text_string, step if step is not None else self.step)
    
    def close(self) -> None:
        """Close writer."""
        self.writer.close()


if __name__ == "__main__":
    # Example usage
    logger = setup_logger("./logs", "test")
    logger.info("This is a test log message")
    
    tb_logger = TensorboardLogger("./logs/tensorboard")
    for i in range(10):
        tb_logger.log_scalar("loss", 0.9 ** i, i)
    tb_logger.close()