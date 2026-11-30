# Code-like retrieval

There is no project tokenizer available, so this uses an explicitly limited **synthetic byte/token protocol**: IDs 4–259 encode UTF-8 bytes and special IDs represent query/control tokens. Payloads are randomized every batch and include identifiers, function/variable names, paths, commands, hexadecimal and long numerical strings, code fragments, configuration values, and punctuation-heavy text.

The training task presents a randomized payload, a query delimiter, then requires exact recovery of every payload byte. Only target recovery positions receive loss. Held-out evaluation uses different randomized payload seeds.

Executed result: local GQA, 34,656 parameters (vocab 260), length 64 / payload span 32, 1,000 steps, seed 0: identifiers, function names, variable names, paths, commands, hex strings, long numbers, code fragments, config values, and punctuation-heavy payloads all reached **≥.999512 exact byte recovery** (nine were 1.000000). This is held-out payload evaluation: training batch seeds differ from evaluation seeds.

For the `path` payload, three seeds reached 1.000000, .999023, and .950684 exact recovery. The third run is a reminder that this is a tiny stochastic optimization, not a solved general-retrieval result.

This validates a short synthetic byte-copy mechanism, not real code understanding, a tokenizer choice, arbitrary-distance retrieval, associative key/value lookup, or a hardware efficiency claim. Distances beyond 32 payload bytes and multi-seed results for every category remain unexecuted.
