import os
import sys
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock

# Test with the exact PID from the debug output
pid = 9208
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

# Test the method directly with the exact same dict structure
payload = {'format': 'mink_shard_lock', 'host': 'Philda-Home', 'pid': pid, 'version': 1}
result = ShardLock._owner_is_definitely_dead(payload)
print(f'_owner_is_definitely_dead result: {result}')

# Also test with the payload as read from JSON (might have different types)
import json
json_str = '{"format":"mink_shard_lock","host":"Philda-Home","pid":9208,"version":1}'
parsed = json.loads(json_str)
print(f'Parsed from JSON: {parsed}, pid type: {type(parsed["pid"])}')
result2 = ShardLock._owner_is_definitely_dead(parsed)
print(f'_owner_is_definitely_dead (from JSON) result: {result2}')