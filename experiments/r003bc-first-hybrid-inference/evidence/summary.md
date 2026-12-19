| Prompt | Backend | Cold load s | Warm prompt tok/s | Warm TTFT ms | Committed decode tok/s | Warm total ms | Effective batch | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| short | portable | 0.048 | 0.37 | 13355.9 | 0.21 | 18140.2 | 5 | 1184.3 |
| short | native | 0.071 | 219.46 | 23.7 | 74.73 | 36.2 | 5 | 1186.8 |
| short | metal | 0.104 | 28.79 | 176.2 | 23.97 | 217.6 | 1 | 1558.3 |
| long | portable | 0.050 | 0.43 | 39234.4 | 0.21 | 44060.7 | 8 | 1184.8 |
| long | native | 0.073 | 256.95 | 67.1 | 74.83 | 79.5 | 8 | 1187.5 |
| long | metal | 0.106 | 32.67 | 521.3 | 26.19 | 558.6 | 1 | 1557.7 |
| short | native-r002 | 0.072 | 218.77 | 23.7 | 74.60 | 36.3 | 5 | 1187.3 |
| long | native-r002 | 0.071 | 264.57 | 65.2 | 74.00 | 77.8 | 8 | 1187.9 |

| Kernel | Shape / batch | Native single µs | Native 8-worker µs | GPU execution µs | GPU command µs |
|---|---|---:|---:|---:|---:|
| r003a | real 3584x1024 / B=1 | 70.0 | 53.0 | 108.6 | 299.2 |
| r003a | real 3584x1024 / B=8 | 354.0 | 145.0 | 153.0 | 402.8 |
| r003a | synthetic 6144x5120 / B=1 | 543.0 | 224.0 | 643.0 | 933.7 |
| r003a | synthetic 6144x5120 / B=8 | 2995.0 | 709.0 | 984.5 | 1675.9 |
| simd | real 3584x1024 / B=1 | 61.0 | 60.0 | 55.9 | 272.9 |
| simd | real 3584x1024 / B=8 | 345.0 | 133.0 | 364.5 | 673.6 |
| simd | synthetic 6144x5120 / B=1 | 588.0 | 223.0 | 395.2 | 678.8 |
| simd | synthetic 6144x5120 / B=8 | 2989.0 | 531.0 | 1109.4 | 1822.7 |
| fused2 | real 3584x1024 / B=1 | 61.0 | 54.0 | 116.6 | 339.1 |
| fused2 | real 3584x1024 / B=8 | 377.0 | 130.0 | 425.4 | 630.0 |
| fused2 | synthetic 6144x5120 / B=1 | 567.0 | 259.0 | 672.2 | 944.6 |
| fused2 | synthetic 6144x5120 / B=8 | 3076.0 | 515.0 | 1166.0 | 1991.4 |
