# Serving impact

Start with the hot shapes and time share observed in serving traces. Rank
configuration choices by how they affect the measured throughput or latency of
the relevant scenarios. For a kernel change, estimate attainable end-to-end
impact and inspect the latest paired results for regressions. Preserve the
actually executed kernel path so the trace can prove engagement. A microbenchmark
gain is insufficient when the serving trace or paired results show a regression.

Workflow reference: https://github.com/alibaba/atrex-kernel-agent

For an objective-driven run, start from the primary search and matching
double-check trace. Compare the weaker attainable gain of the pair. Prefer one
hypothesis that affects a dominant compute family or critical stall over an
easy edit to a small operator. Distinguish a library symbol from its Python
dispatch path. Verify the path with candidate dispatch evidence before claiming
the family-level share is attributable to the edited Unit.

Reuse clean trace evidence for an identical source revision, flags, workload
and capture mode. Profile a new incumbent, a newly relevant workload, or a
material regression whose cause would change the next experiment. A rejected
candidate does not warrant re-profiling the unchanged baseline.

Treat local trial history as measurement evidence scoped to its tested source,
configuration, hardware, workload and metric. A promoted candidate with no
final delivery is provisional. Learn from an isolated kernel gain that failed
serving validation without treating it as a deployment improvement. Do not
infer a performance loss from a transport, proposal, or startup failure.
