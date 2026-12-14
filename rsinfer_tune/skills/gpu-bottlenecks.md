# GPU bottlenecks

Classify the dominant cost using available counters or trace evidence. For
memory pressure check access stride, repeated reads, and traffic. For low
occupancy compare register use, tile size, and available parallel work. For
compute pressure inspect instruction mix and utilization. If counters are
missing, label the diagnosis a hypothesis. Pick one change that discriminates
between explanations and predict its effect on the weighted shape set.

Workflow reference: https://github.com/meta-pytorch/KernelAgent
