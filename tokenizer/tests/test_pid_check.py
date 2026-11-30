import os
import sys
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock

# Test with one of the PIDs from the test
pid = 12368
print(f'Testing PID {pid}...')
try:
    os.kill(pid, 0)
    print('os.kill succeeded - process exists')
except ProcessLookupError:
    print('ProcessLookupError - process does not exist')
except OSError as e:
    print(f'OSError: {e}, winerror: {getattr(e, "winerror", None)}')
except PermissionError:
    print('PermissionError')
except Exception as e:
    print(f'Other error: {type(e).__name__}: {e}')

# Test the method directly
payload = {'format': 'mink_shard_lock', 'version': 1, 'pid': pid, 'host': 'Philda-Home'}
result = ShardLock._owner_is_definitely_dead(payload)
print(f'_owner_is_definitely_dead result: {result}')