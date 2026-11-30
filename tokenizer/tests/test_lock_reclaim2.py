import os
import tempfile
import sys
import subprocess

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))

script = f'''
import os, sys
sys.path.insert(0, r"{src_path}")
print("Starting script", flush=True)
try:
    from mink_tokenizer.storage import ShardLock
    print("Imported ShardLock", flush=True)
except Exception as e:
    print(f"Import failed: {{e}}", flush=True)
    sys.exit(1)

from pathlib import Path

lock_path = Path.cwd() / ".test.lock"
print(f"Lock path: {{lock_path}}", flush=True)
lock = ShardLock(lock_path)
print("Created lock", flush=True)
lock.acquire()
print(f"Lock acquired by PID {{os.getpid()}}", flush=True)
# Write lock path to a known location for parent to read
with open(r"C:\\\\temp\\\\lock_path.txt", "w") as f:
    f.write(str(lock_path))
os._exit(0)
'''

with tempfile.TemporaryDirectory() as temp:
    os.chdir(temp)
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=10)
    print(f'Subprocess stdout: {result.stdout}')
    print(f'Subprocess stderr: {result.stderr}')
    print(f'Subprocess returncode: {result.returncode}')
    
    # Read lock path from file
    with open(r"C:\temp\lock_path.txt") as f:
        lock_path = f.read().strip()
    
    print(f'Lock path from file: {lock_path}')
    print(f'Lock file exists: {os.path.exists(lock_path)}')
    if os.path.exists(lock_path):
        with open(lock_path) as f:
            print(f'Lock content: {f.read()}')
    
    sys.path.insert(0, src_path)
    from mink_tokenizer.storage import ShardLock
    from pathlib import Path
    
    lock2 = ShardLock(Path(lock_path))
    try:
        lock2.acquire(reclaim_stale=True)
        print('Reclaim succeeded!')
    except Exception as e:
        print(f'Reclaim failed: {e}')