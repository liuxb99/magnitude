# ODA SM120: classify timing evidence before interpreting a kernel profile

An ODA-local agent authored this small reporting predicate. The isolated validator accepted the first typed submission, compiled the resulting source and passed **336/336** independent offline cases. This is a reproducible acceptance fixture, not a GPU profile, a kernel patch, or measured acceleration.

```python
def classify_cuda_timing_sample(metric_kind, same_stream, repetitions, elapsed_ns):
    return ('not_kernel_evidence' if metric_kind != 'cuda_event' else 'cross_stream' if not same_stream else 'too_few_samples' if repetitions < 9 else 'below_resolution' if elapsed_ns < 500 else 'eligible_cuda_event')
```

The upstream [CUDA profiling source](https://github.com/magnitudedev/magnitude/blob/3cfc213a23f2cd9bccf80a4296d8f5d6a0f9d687/inference/seismic/backends/cuda/src/profile.rs#L970-L981) describes 500 ns as approximate event clock quantization, **not** empty-kernel latency. The [same-stream probe](https://github.com/magnitudedev/magnitude/blob/3cfc213a23f2cd9bccf80a4296d8f5d6a0f9d687/inference/seismic/backends/cuda/src/profile.rs#L1373-L1425) records events around known work on the same opened stream. Nine repetitions here is a reporting fixture threshold, not evidence that any nine timings are statistically sufficient for production. End-to-end decode time, scheduler graph counters, and SSD/CPU expert counters remain useful, but are not CUDA kernel durations.

To collect a comparable SM120 result later, use an owned CUDA context/stream, named same-stream intervals, a bounded warm-up and a separately timed terminal request; retain mixture/copy overlaps, configuration and acceptance counters. Treat timings below event resolution and unknown stream relationships as unqualified. Do not round an unqualified observation down to a fast zero. No live profiler or runtime hook was installed for this evidence.

The stock Magnitude 0.3.22 Windows preview was **not executed**: the installed-launcher containment requirement blocked reaching the official preview RPC in the non-installed isolation scope. Therefore no CUDA residency, throughput or comparative speed gain is reported.
