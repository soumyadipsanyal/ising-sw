# Error-bar check

Each case repeats a run of 2,000,000 sweeps (Metropolis) or cluster steps with 60 independent seeds. Without bias, the mean of the runs agrees with the exact value within about two errors of the mean. If the error bars are the right size, the spread of the run results divided by the average reported error is close to 1, and about 5% of runs lie beyond two error bars.

| algorithm | L | T | quantity | runs | mean of runs minus exact | in errors of the mean | spread / reported error | fraction beyond 2 errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Metropolis | 4 | 1.5000 | e | 60 | +2.56e-06 ± 2.7e-05 | +0.1 | 0.99 | 0.05 |
| Metropolis | 4 | 1.5000 | c_V | 60 | +5.70e-05 ± 1.4e-04 | +0.4 | 0.99 | 0.05 |
| cluster | 4 | 1.5000 | e | 60 | -1.37e-06 ± 1.8e-05 | -0.1 | 1.08 | 0.02 |
| cluster | 4 | 1.5000 | c_V | 60 | -1.26e-05 ± 8.9e-05 | -0.1 | 1.07 | 0.03 |

Run time 83 s.
