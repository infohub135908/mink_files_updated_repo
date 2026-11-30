import os
import sys
import socket
sys.path.insert(0, 'src')
from mink_tokenizer.storage import ShardLock

# Check hostname
print(f'socket.gethostname(): {socket.gethostname()}')

# Test with the dead PID from the test
pid = 27360
payload = {'format': 'mink_shard_lock', 'version': 1, 'pid': pid, 'host': 'Philda-Home'}
result = ShardLock._owner_is_definitely_dead(payload)
print(f'_owner_is_definitely_dead result: {result}')

# Test with wrong hostname
payload2 = {'format': 'mink_shard_lock', 'version': 1, 'pid': pid, 'host': 'wrong-host'}
result2 = ShardLock._owner_is_definitely_dead(payload2)
print(f'_owner_is_definitely_dead (wrong host) result: {result2}')