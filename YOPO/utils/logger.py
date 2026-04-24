# utils/logger.py

import sys
import os

class Logger:
    def __init__(self, exp_dir, filename="log.txt"):
        self.exp_dir = exp_dir
        self.filename = filename
        self.log_file = None
        self.old_stdout = None

    def start(self):
        """Redirect stdout to a log file."""
        os.makedirs(self.exp_dir, exist_ok=True)
        self.old_stdout = sys.stdout
        log_path = os.path.join(self.exp_dir, self.filename)
        self.log_file = open(log_path, "w")
        sys.stdout = self
        print(f"Logging to {log_path}")

    def stop(self):
        """Restore stdout and close log file."""
        if self.old_stdout:
            sys.stdout = self.old_stdout
            self.old_stdout = None
        if self.log_file:
            self.log_file.close()
            self.log_file = None
            
    def write(self, message):
        self.old_stdout.write(message)
        if self.log_file:
            self.log_file.write(message)

    def flush(self):
        self.old_stdout.flush()
        if self.log_file:
            self.log_file.flush()