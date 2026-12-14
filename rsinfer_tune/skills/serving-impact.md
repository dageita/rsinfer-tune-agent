# Serving impact

Start with the hot shapes and time share observed in serving traces. Rank
configuration choices by how they affect the measured throughput or latency of
the relevant scenarios. For a kernel change, estimate attainable end-to-end
impact and inspect the latest paired results for regressions. Preserve the
actually executed kernel path so the trace can prove engagement. A microbenchmark
gain is insufficient when the serving trace or paired results show a regression.

Workflow reference: https://github.com/alibaba/atrex-kernel-agent
