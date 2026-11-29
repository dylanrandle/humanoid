"""Recorder process defaults."""

from pathlib import Path

import lcm

from humanoid.config.api import API_REQUEST_TIMEOUT_SECONDS

LCM_LOGGER_COMMAND = str((Path(lcm.LCM_BIN_DIR) / "lcm-logger").resolve())
ALL_CHANNELS_PATTERN = ".*"
RECORDING_POLL_SECONDS = 0.1
# Allow the logger to drain its pending disk writes after SIGINT, including on SD storage.
RECORDING_STOP_TIMEOUT_SECONDS = 15.0
RECORDING_REQUEST_TIMEOUT_SECONDS = RECORDING_STOP_TIMEOUT_SECONDS + API_REQUEST_TIMEOUT_SECONDS
RECORDING_WORKER_JOIN_TIMEOUT_SECONDS = 2.0
RECORDING_FEEDBACK_POLL_SECONDS = 0.5
