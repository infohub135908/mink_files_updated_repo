import os
import sys
import json
import socket
import tempfile
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock, canonical_json_bytes, fsync_handle, LockContentionError
from pathlib import Path

# Simulate the acquire logic with debug output
with tempfile.TemporaryDirectory() as temp:
    lock_path = Path(temp) / '.test.lock'
    
    # Create lock file with a dead PID (from the test)
    dead_pid = 12368
    payload = {"format": "mink_shard_lock", "version": 1, "pid": dead_pid, "host": socket.gethostname()}
    lock_path.write_text(json.dumps(payload))
    
    print(f'Created lock file with dead PID {dead_pid}')
    print(f'Lock content: {lock_path.read_text()}')
    
    # Test _owner_is_definitely_dead
    result = ShardLock._owner_is_definitely_dead(payload)
    print(f'_owner_is_definitely_dead: {result}')
    
    # Now manually trace through acquire logic
    reclaim_stale = True
    for attempt in range(2):
        print(f'\nAttempt {attempt}:')
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            print('  Created new lock file')
            with os.fdopen(descriptor, "wb") as handle: 
                handle.write(canonical_json_bytes(payload))
                fsync_handle(handle)
            print('  Acquired!')
            break
        except FileExistsError:
            print(f'  FileExistsError, reclaim_stale={reclaim_stale}, attempt={attempt}')
            condition = not reclaim_stale or attempt
            print(f'  Condition (not reclaim_stale or attempt): {condition}')
            if condition:
                print('  Would raise LockContentionError')
                raise LockContentionError(f"active or unverifiable shard lock: {lock_path}")
            try: 
                existing = json.loads(lock_path.read_text(encoding="utf-8"))
                print(f'  Read existing: {existing}')
            except (OSError, json.JSONDecodeError) as e:
                print(f'  Read error: {e}')
                raise LockContentionError(f"unverifiable shard lock: {lock_path}")
            dead = ShardLock._owner_is_definitely_dead(existing)
            print(f'  _owner_is_definitely_dead: {dead}')
            if not dead:
                print('  Would raise LockContentionError (owner not dead)')
                raise LockContentionError(f"active or unverifiable shard lock: {lock_path}")
            print('  Unlinking old lock')
            lock_path.unlink()
            print('  Continuing to next attempt')
    else:
        raise LockContentionError(f"could not acquire shard lock: {lock_path}")
    
    print('\nSUCCESS: Lock acquired!')