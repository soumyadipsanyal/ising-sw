# Error-bar check

Each case repeats a run of 2,000,000 sweeps (Metropolis) or cluster steps with 50 independent seeds. Without bias, the mean of the runs agrees with the exact value within about two errors of the mean. If the error bars are the right size, the spread of the run results divided by the average reported error is close to 1, and about 5% of runs lie beyond two error bars.

| algorithm | L | T | quantity | runs | mean of runs minus exact | in errors of the mean | spread / reported error | fraction beyond 2 errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Metropolis | 4 | 1.5000 | e | 50 | -6.29e-05 ± 3.0e-05 | -2.1 | 0.99 | 0.06 |
| Metropolis | 4 | 1.5000 | c_V | 50 | -3.10e-04 ± 1.6e-04 | -2.0 | 1.01 | 0.06 |
| Metropolis | 4 | 3.0000 | e | 50 | -3.79e-05 ± 1.4e-04 | -0.3 | 1.17 | 0.04 |
| Metropolis | 4 | 3.0000 | c_V | 50 | -1.29e-05 ± 9.9e-05 | -0.1 | 1.21 | 0.10 |
| cluster | 4 | 1.5000 | e | 50 | -1.64e-05 ± 1.9e-05 | -0.9 | 1.04 | 0.08 |
| cluster | 4 | 1.5000 | c_V | 50 | -3.05e-05 ± 9.2e-05 | -0.3 | 1.01 | 0.06 |
| cluster | 4 | 3.0000 | e | 50 | +6.12e-05 ± 9.4e-05 | +0.6 | 1.06 | 0.04 |
| cluster | 4 | 3.0000 | c_V | 50 | +4.11e-05 ± 8.0e-05 | +0.5 | 1.06 | 0.06 |

Run time 169 s.
