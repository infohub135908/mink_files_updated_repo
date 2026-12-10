import ctypes
import sys
import os

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullExtendedVirtual", ctypes.c_ulonglong),
    ]

ms = MEMORYSTATUSEX()
ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))

print("=== ENVIRONMENT AUDIT ===")
print("Python:", sys.version)
print("Total RAM GB:", round(ms.ullTotalPhys / 1024**3, 2))
print("Avail RAM GB:", round(ms.ullAvailPhys / 1024**3, 2))
print("Memory load %:", ms.dwMemoryLoad)
print("CPU count (os):", os.cpu_count())

import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CPU thread count (torch):", torch.get_num_threads())

# Check optional deps
for mod in ["fairscale", "einops", "causal_conv1d", "triton"]:
    try:
        m = __import__(mod)
        print(f"{mod}: available ({getattr(m, '__version__', 'n/a')})")
    except Exception as e:
        print(f"{mod}: NOT available")
