import os
import sys
import json
import socket
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock, canonical_json_bytes, fsync_handle
from pathlib import Path

# Test the acquire logic manually
with open(r"C:\Users\user\AppData\Local\Temp\tmpsyiue388\.test.lock") as f:
    existing = json.loads(f.read())

print(f'Existing lock: {existing}')
print(f'Current hostname: {socket.gethostname()}')
print(f'Lock hostname: {existing.get("host")}')
print(f'Host match: {existing.get("host") == socket.gethostname()}')

# Test _owner_is_definitely_dead
from mink_tokenizer.storage import ShardLock
result = ShardLock._owner_is_definitely_dead(existing)
print(f'_owner_is_definitely_dead: {result}')

# Now test acquire directly
lock_path = Path(r"C:\Users\user\AppData\Local\Temp\tmpsyiue388\.test.lock")
lock = ShardLock(lock_path)
try:
    lock.acquire(reclaim_stale=True)
    print('Acquire succeeded!')
except Exception as e:
    print(f'Acquire failed: {e}')