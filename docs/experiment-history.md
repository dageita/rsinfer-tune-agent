# RSInfer local experiment history

16 runs, 71 recorded trials.

Promotion is a candidate decision. A final delivered improvement requires final acceptance.
Infrastructure, proposal, and validation failures do not establish a performance regression.

## Outcome counts

- infrastructure: 16
- kernel_rejected: 4
- promoted: 2
- proposal: 16
- serving_rejected: 30
- validation: 3

## Run index

| Run | State | Trials | Final delivery | Detail |
|---|---|---:|---|---|
| run-L20-20261206T082204Z-z7h6lddl | failed | 0 | — | model source edits need --allow-model-code, tasks and enabled profiling |
| run-L20-20261206T082746Z-li647kx0 | failed | 0 | — | do not run model-generated GPU code as root |
| run-L20-20261206T083706Z-3r_b3wpq | failed | 0 | — | initial profiling did not produce any usable trace; inspect profiles/baseline |
| run-L20-20261206T120723Z-zv68nhm_ | failed | 0 | — | initial profiling did not produce any usable trace; inspect profiles/baseline |
| run-L20-20261206T130222Z-ky4aqb00 | completed | 7 | improved | improved |
| run-L20-20261208T075521Z-5qwcpzp3 | failed | 0 | — | check-qa-c6: prompt corpus is smaller than requests + warmup |
| run-L20-20261208T084407Z-dz1u0lnw | failed | 0 | — | loopback port 30000 is not available: [Errno 98] Address already in use |
| run-L20-20261208T141059Z-33ufu9k1 | failed | 0 | — | git rev-parse failed: fatal: Needed a single revision |
| run-L20-20261208T141704Z-0p2ea8vu | paused | 0 | — | stop requested; in-flight evidence will not be reused |
| run-L20-20261208T145215Z-z0y98isd | paused | 0 | — | stop requested; in-flight evidence will not be reused |
| run-L20-20261209T021940Z-0ks4jr8v | paused | 5 | — | stop requested; in-flight evidence will not be reused |
| run-L20-20261210T063222Z-21uxh1uz | completed | 5 | no_candidate_validated | no_candidate_validated |
| run-L20-20261211T034757Z-b_vhhcc7 | paused | 0 | — | stop requested; in-flight evidence will not be reused |
| run-L20-20261211T042702Z-hlnauwm1 | paused | 53 | — | stop requested; in-flight evidence will not be reused |
| run-L20-20261214T041752Z-259j9062 | completed | 1 | no_candidate_validated | no_candidate_validated \| no eligible candidates remain \| 1/100 trials |
| run-L20-20261214T061254Z-ydy4d6yy | failed | 0 | — | initial profiling did not produce any usable trace; inspect profiles/baseline |

## run-L20-20261206T130222Z-ky4aqb00

| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |
|---|---|---|---|---:|---:|---|
| t001-config | batch_24 | serving_rejected | — | +0.798% | — | text-generation-c10/output_throughput: gain 0.80%, worst 0.80% (required 2.00%) |
| t002-config | overlap | promoted | — | +12.481% | — | verified |
| t003-config | prefill_budget_4096 | serving_rejected | — | +0.022% | — | text-generation-c10/output_throughput: gain 0.02%, worst 0.02% (required 2.00%) |
| t004-config | prefill_budget_1024 | serving_rejected | — | -0.016% | — | text-generation-c10/output_throughput: gain -0.02%, worst -0.02% (required 2.00%) |
| t005-kernel | qwen35-gdn-packed-decode | proposal | text-generation-c10 | — | — | trace_marker must be a unique tune_&lt;lowercase_identifier&gt; |
| t006-kernel | qwen35-gdn-packed-decode | kernel_rejected | text-generation-c10 | — | -1.273% | kernel gate: weighted operator latency gain -1.27% &lt; 3.00% |
| t007-kernel | qwen35-gdn-packed-decode | proposal | text-generation-c10 | — | — | trace_marker must be a unique tune_&lt;lowercase_identifier&gt; |

## run-L20-20261209T021940Z-0ks4jr8v

| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |
|---|---|---|---|---:|---:|---|
| t001-config | overlap | promoted | check-text-generation-c6 | +12.634% | — | verified |
| t002-config | prefill_budget_4096 | serving_rejected | text-generation-c6 | -0.009% | — | text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%) |
| t003-config | batch_24 | serving_rejected | text-generation-c6 | -0.048% | — | text-generation-c6/output_throughput: gain -0.05%, worst -0.05% (required 2.00%) |
| t004-config | prefill_budget_1024 | serving_rejected | text-generation-c6 | +0.014% | — | text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%) |
| t005-config | graph_buckets_16 | serving_rejected | text-generation-c6 | +0.195% | — | text-generation-c6/output_throughput: gain 0.19%, worst 0.19% (required 2.00%) |

## run-L20-20261210T063222Z-21uxh1uz

| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |
|---|---|---|---|---:|---:|---|
| t001-config | graph_buckets_16 | serving_rejected | text-generation-c6 | +0.083% | — | text-generation-c6/output_throughput: gain 0.08%, worst 0.08% (required 2.00%) |
| t002-config | batch_24 | serving_rejected | text-generation-c6 | -0.035% | — | text-generation-c6/output_throughput: gain -0.04%, worst -0.04% (required 2.00%) |
| t003-config | prefill_budget_4096 | serving_rejected | text-generation-c6 | -0.038% | — | text-generation-c6/output_throughput: gain -0.04%, worst -0.04% (required 2.00%) |
| t004-config | batch_8 | serving_rejected | text-generation-c6 | -0.013% | — | text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%) |
| t005-config | prefill_budget_1024 | serving_rejected | text-generation-c6 | -0.000% | — | text-generation-c6/output_throughput: gain -0.00%, worst -0.00% (required 2.00%) |

## run-L20-20261211T042702Z-hlnauwm1

| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |
|---|---|---|---|---:|---:|---|
| t001-kernel | qwen35-gdn-packed-decode | serving_rejected | text-generation-c6 | +0.052% | +8.231% | text-generation-c6/output_throughput: gain 0.05%, worst 0.05% (required 2.00%) |
| t002-kernel | qwen35-gdn-packed-decode | kernel_rejected | text-generation-c40 | — | +0.858% | kernel gate: weighted operator latency gain 0.86% &lt; 3.00% |
| t003-kernel | qwen35-gdn-packed-decode | validation | text-generation-c40 | — | — | old source fragment is not an exact unique match: engine/kernels/triton/fla/fused_recurrent.py |
| t004-kernel | qwen35-gdn-packed-decode | validation | text-generation-c40 | — | — | trace marker must be introduced by the patch |
| t005-kernel | qwen35-gdn-packed-decode | kernel_rejected | text-generation-c40 | — | -0.121% | kernel gate: weighted operator latency gain -0.12% &lt; 3.00% |
| t006-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | serving_rejected | text-generation-c6 | -0.009% | — | text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%) |
| t007-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.002% | — | text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%) |
| t008-kernel | _fused_qkvzba_causal_conv1d_update_contiguous_kernel | serving_rejected | text-generation-c6 | -0.019% | — | text-generation-c6/output_throughput: gain -0.02%, worst -0.02% (required 2.00%) |
| t009-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | edits must be an array (1–16 entries) |
| t010-kernel | _fused_qkvzba_causal_conv1d_update_contiguous_kernel | proposal | text-generation-c40 | — | — | discovered proposal must edit the observed kernel symbol |
| t011-kernel | _fused_qkvzba_causal_conv1d_update_contiguous_kernel | serving_rejected | text-generation-c6 | -0.049% | — | text-generation-c6/output_throughput: gain -0.05%, worst -0.05% (required 2.00%) |
| t012-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | serving_rejected | text-generation-c6 | -0.018% | — | text-generation-c6/output_throughput: gain -0.02%, worst -0.02% (required 2.00%) |
| t013-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.033% | — | text-generation-c6/output_throughput: gain 0.03%, worst 0.03% (required 2.00%) |
| t014-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.003% | — | text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%) |
| t015-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | serving_rejected | text-generation-c6 | +0.000% | — | text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%) |
| t016-kernel | chunk_fwd_kernel_o | serving_rejected | text-generation-c6 | -0.004% | — | text-generation-c6/output_throughput: gain -0.00%, worst -0.00% (required 2.00%) |
| t017-kernel | _fused_qk_rmsnorm_rope_gate_kernel | serving_rejected | text-generation-c6 | -0.011% | — | text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%) |
| t018-kernel | recompute_w_u_fwd_kernel | serving_rejected | text-generation-c6 | +0.026% | — | text-generation-c6/output_throughput: gain 0.03%, worst 0.03% (required 2.00%) |
| t019-kernel | _causal_conv1d_fwd_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t020-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | serving_rejected | text-generation-c6 | +0.002% | — | text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%) |
| t021-kernel | _layer_norm_fwd_1pass_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t022-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | duplicate proposal for this revision |
| t023-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.038% | — | text-generation-c6/output_throughput: gain 0.04%, worst 0.04% (required 2.00%) |
| t024-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | duplicate proposal for this revision |
| t025-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t026-kernel | _fused_qkvzba_causal_conv1d_update_contiguous_kernel | validation | text-generation-c40 | — | — | RSInfer failed to commit a loopback startup: /src/rsinfer-tune-agent/runs/run-L20-20261211T042702Z-hlnauwm1/trials/t026-kernel/engagement/b/rsinfer-run/control/control.json |
| t027-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | duplicate proposal for this revision |
| t028-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | duplicate proposal for this revision |
| t029-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | -0.083% | — | text-generation-c6/output_throughput: gain -0.08%, worst -0.08% (required 2.00%) |
| t030-kernel | _layer_norm_fwd_1pass_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t031-kernel | _layer_norm_fwd_1pass_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t032-kernel | _layer_norm_fwd_1pass_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t033-kernel | chunk_gated_delta_rule_fwd_kkt_solve_kernel | proposal | longcontext-c80 | — | — | discovered proposal must edit the observed kernel symbol |
| t034-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.014% | — | text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%) |
| t035-kernel | _fused_qkvzba_causal_conv1d_update_contiguous_kernel | serving_rejected | text-generation-c6 | +0.055% | — | text-generation-c6/output_throughput: gain 0.05%, worst 0.05% (required 2.00%) |
| t036-kernel | chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | proposal | longcontext-c80 | — | — | duplicate proposal for this revision |
| t037-kernel | _layer_norm_fwd_1pass_kernel | serving_rejected | text-generation-c6 | +0.013% | — | text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%) |
| t038-kernel | _fused_sigmoid_mul_kernel | infrastructure | qa-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t039-kernel | chunk_fwd_kernel_o | infrastructure | summarization-c80 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t040-kernel | _fused_qk_rmsnorm_rope_gate_kernel | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t041-kernel | _causal_conv1d_fwd_kernel | infrastructure | summarization-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t042-kernel | _fused_sigmoid_mul_kernel | infrastructure | qa-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t043-kernel | _fused_qk_rmsnorm_rope_gate_kernel | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t044-kernel | chunk_fwd_kernel_o | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t045-kernel | _causal_conv1d_fwd_kernel | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t046-kernel | _fused_sigmoid_mul_kernel | infrastructure | qa-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t047-kernel | _fused_qk_rmsnorm_rope_gate_kernel | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t048-kernel | chunk_fwd_kernel_o | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t049-kernel | _causal_conv1d_fwd_kernel | infrastructure | summarization-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t050-kernel | _fused_sigmoid_mul_kernel | infrastructure | qa-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t051-kernel | _fused_qk_rmsnorm_rope_gate_kernel | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t052-kernel | chunk_fwd_kernel_o | infrastructure | document-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |
| t053-kernel | _causal_conv1d_fwd_kernel | infrastructure | summarization-c6 | — | — | request failed at aio-ici.lenovo.com/v1/chat/completions: &lt;urlopen error [Errno 111] Connection refused&gt; |

## run-L20-20261214T041752Z-259j9062

| Trial | Direction | Result | Workload | Serving gain | Kernel gain | Evidence |
|---|---|---|---|---:|---:|---|
| t001-kernel | qwen35-bf16-linear-projection | kernel_rejected | text-generation-c40 | — | -0.743% | kernel gate: small_with_bias: kernel regression -9.42%; weighted operator latency gain -0.74% &lt; 3.00% |
