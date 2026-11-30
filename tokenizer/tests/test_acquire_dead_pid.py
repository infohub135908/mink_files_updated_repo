import os
import sys
import json
import socket
import tempfile
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock, canonical_json_bytes, fsync_handle
from pathlib import Path

# Create a lock file manually with a dead PID
with tempfile.TemporaryDirectory() as temp:
    lock_path = Path(temp) / '.test.lock'
    
    # Create lock file with a dead PID (use a high number that won't exist)
    dead_pid = 999999
    payload = {"format": "mink_shard_lock", "version": 1, "pid": dead_pid, "host": socket.gethostname()}
    lock_path.write_text(json.dumps(payload))
    
    print(f'Created lock file with dead PID {dead_pid}')
    print(f'Lock content: {lock_path.read_text()}')
    
    # Test _owner_is_definitely_dead
    from mink_tokenizer.storage import ShardLock
    result = ShardLock._owner_is_definitely_dead(payload)
    print(f'_owner_is_definitely_dead: {result}')
    
    # Now test acquire
    lock = ShardLock(lock_path)
    try:
        lock.acquire(reclaim_stale=True)
        print('Acquire succeeded!')
    except Exception as e:
        print(f'Acquire failed: {e}')
        import traceback
        traceback.print_exc()