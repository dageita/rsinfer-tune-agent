# Measured iteration

Use one testable change per candidate. State which measured symptom motivates it,
what should improve, and which shapes could regress. Keep dtype, layout, edge
cases and state updates equivalent to the accepted implementation. Treat a
failed correctness test as a failed candidate. Use measurements from the
current accepted revision and avoid retrying the same edit without new evidence.

Workflow reference: https://github.com/NVlabs/kda
