"""Pytest collection guard for historical scratch diagnostics.

These files are manual lock-debugging scratch scripts, not tests: they execute
at import time and write to fixed ``C:\\temp`` paths.  They are kept on disk
but must not be collected by the canonical suite.
"""
collect_ignore = [
    "test_acquire_dead_pid.py",
    "test_acquire_debug.py",
    "test_acquire_trace.py",
    "test_dead_pid.py",
    "test_hostname.py",
    "test_lock_reclaim.py",
    "test_lock_reclaim2.py",
    "test_pid_9208.py",
    "test_pid_check.py",
]
