**Correction: released versions are affected too (v0.5.1 through v0.5.23)**

My report said no PyPI release is affected. That was wrong: I only checked routing, which is per row before #47260. Released versions leak through a different mechanism in the detokenizer's per-`rid` state.

In `DetokenizerManager._decode_batch_token_id_output` (v0.5.23 `detokenizer_manager.py`), for each row in a batch, an existing `rid` takes `s.decode_ids.extend(<row ids>)` and immediately slices `read_ids = s.decode_ids[s.surr_offset:]`. The offsets only advance after the whole batch is decoded. When the two same-`rid` requests decode in the same scheduler batch (the normal case for concurrent requests), the later row's `read_ids` include the earlier row's new tokens. Its text delta therefore carries the other request's tokens, and it is delivered correctly to its own client.

CPU reproduction against the unmodified v0.5.23 `_decode_batch_token_id_output` (fake tokenizer renders id `t` as `"t."`; A on worker-a, B on worker-b, same `rid`):

```
== A and B decode in the same batch
  row of A (new ids [1, 10]) -> delivered to A's worker: '10.'
  row of B (new ids [6, 70]) -> delivered to B's worker: '10.6.70.'
  row of A (new ids [11]) -> delivered to A's worker: '11.'
  row of B (new ids [71]) -> delivered to B's worker: '11.71.'
  row of A (new ids [12]) -> delivered to A's worker: '12.'
  row of B (new ids [72]) -> delivered to B's worker: '12.72.'
```

When the two rows land in different batches, nothing mixes.

Affected range: `--tokenizer-worker-num` was added in #6555 (2025-08-08) and first released in v0.5.1. v0.5.1, v0.5.10, v0.5.16 and v0.5.23 all use this same rid-keyed `extend`-then-slice structure. I ran the reproduction on v0.5.23 only; the other versions are inferred from the code. Together with the routing path that #47260 introduced on `main`, every release since v0.5.1 that runs with `--tokenizer-worker-num > 1` is affected.

The suggested fix (making client rids unique at the `TokenizerManager` entry, like the Rust `Rid::from_client`) covers both mechanisms. A backport to a patch release may be worth considering.
