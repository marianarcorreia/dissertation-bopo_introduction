# Metrics report: batching_constraint:compare_d2

- created: 2026-11-29T19:31:04
- git: batching_constraint @ 2ba3fbc2 (uncommitted changes)
- device: cuda
- models file: candidate_models/model_params.json

## data/batching/instances

Mean ± 95% CI half-width.

| Model | Run | Repr. | n | Makespan | RE (CP-SAT) | RE (LB) | Score | Viol./step | ms/decision | GPU peak MB | RSS MB | Action distinct | Structure gain | Eff. rank | Heterophily (emb) | Heterophily (feat) | Batch size | Batched ops | Feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 814023052835086.pth | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | ojmb_node_v2 | 40 | 405.7 ± 28.8 | 0.1300 ± 0.0305 | 0.1950 ± 0.0599 | 0.8908 ± 0.0230 | 0.0000 ± 0.0000 | 68.3425 ± 2.9354 | 30.0212 ± 0.1538 | 1340.6 ± 1.3 | 0.9993 ± 0.0010 | 1.0168 ± 0.0034 | 0.3825 ± 0.0097 | 0.3805 ± 0.0028 | 0.3658 ± 0.0062 | 1.1111 ± 0.0151 | 0.1919 ± 0.0228 | 1.0000 |
| 801911654859808.pth | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 40 | 403.9 ± 26.4 | 0.1283 ± 0.0357 | 0.1919 ± 0.0583 | 0.8942 ± 0.0263 | 0.0000 ± 0.0000 | 61.1620 ± 1.6194 | 31.8395 ± 5.1456 | 1362.5 ± 0.9 | 0.9996 ± 0.0007 | 1.0187 ± 0.0040 | 0.3145 ± 0.0088 | 0.3350 ± 0.0045 | 0.3319 ± 0.0075 | 1.1215 ± 0.0185 | 0.2063 ± 0.0283 | 1.0000 |
| 935685383141427.pth | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | ojmb_base_v2 | 40 | 400.5 ± 25.8 | 0.1183 ± 0.0267 | 0.1815 ± 0.0534 | 0.8989 ± 0.0210 | 0.0000 ± 0.0000 | 54.1851 ± 1.2479 | 49.8921 ± 0.1532 | 1242.0 ± 0.8 | 0.9995 ± 0.0009 | 1.0207 ± 0.0051 | 0.2812 ± 0.0096 | 0.3627 ± 0.0040 | 0.3627 ± 0.0064 | 1.1182 ± 0.0176 | 0.2013 ± 0.0268 | 1.0000 |
| 149005691968570.pth | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 40 | 398.3 ± 25.3 | 0.1123 ± 0.0278 | 0.1751 ± 0.0533 | 0.9043 ± 0.0222 | 0.0000 ± 0.0000 | 54.4782 ± 2.0778 | 74.3787 ± 0.1532 | 1243.3 ± 0.8 | 0.9999 ± 0.0003 | 1.0150 ± 0.0029 | 0.2853 ± 0.0087 | 0.3629 ± 0.0042 | 0.3457 ± 0.0068 | 1.1234 ± 0.0161 | 0.2083 ± 0.0236 | 1.0000 |
| 38030729443917.pth | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | ojmb_node_v2 | 40 | 402.1 ± 24.3 | 0.1252 ± 0.0293 | 0.1878 ± 0.0518 | 0.8944 ± 0.0228 | 0.0000 ± 0.0000 | 84.4831 ± 0.9122 | 57.0818 ± 0.1538 | 562.6 ± 0.9 | 0.9996 ± 0.0008 | 1.0135 ± 0.0032 | 0.3943 ± 0.0086 | 0.3894 ± 0.0033 | 0.3638 ± 0.0066 | 1.1160 ± 0.0165 | 0.1989 ± 0.0245 | 1.0000 |
| 603361675692974.pth | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | ojmb_edge_v2 | 40 | 407.1 ± 25.9 | 0.1376 ± 0.0258 | 0.2023 ± 0.0556 | 0.8833 ± 0.0198 | 0.0000 ± 0.0000 | 66.9558 ± 1.3444 | 115.8 ± 0.2 | 565.2 ± 1.2 | 0.9992 ± 0.0014 | 1.0166 ± 0.0037 | 0.2621 ± 0.0078 | 0.3340 ± 0.0048 | 0.3242 ± 0.0067 | 1.0835 ± 0.0152 | 0.1444 ± 0.0232 | 1.0000 |
| 57920169926805.pth | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | ojmb_base_v2 | 40 | 398.6 ± 24.5 | 0.1135 ± 0.0219 | 0.1757 ± 0.0483 | 0.9014 ± 0.0175 | 0.0000 ± 0.0000 | 57.8775 ± 2.3564 | 112.5 ± 20.4 | 539.2 ± 3.3 | 0.9998 ± 0.0002 | 1.0182 ± 0.0051 | 0.2127 ± 0.0070 | 0.3645 ± 0.0042 | 0.3580 ± 0.0064 | 1.1127 ± 0.0182 | 0.1917 ± 0.0279 | 1.0000 |
| 255475133880190.pth | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | ojmb_feat_v2 | 40 | 404.0 ± 26.8 | 0.1273 ± 0.0286 | 0.1905 ± 0.0534 | 0.8923 ± 0.0216 | 0.0000 ± 0.0000 | 60.9329 ± 1.0432 | 74.1844 ± 0.1532 | 515.3 ± 0.9 | 0.9993 ± 0.0013 | 1.0126 ± 0.0025 | 0.2736 ± 0.0086 | 0.3619 ± 0.0041 | 0.3432 ± 0.0068 | 1.1136 ± 0.0192 | 0.1901 ± 0.0290 | 1.0000 |
| 135502049729475.pth | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | ojmb_node_v2 | 40 | 408.1 ± 25.5 | 0.1412 ± 0.0343 | 0.2045 ± 0.0545 | 0.8834 ± 0.0251 | 0.0000 ± 0.0000 | 110.1 ± 3.9 | 100.6 ± 0.2 | 390.1 ± 35.4 | 1.0000 ± 0.0000 | 1.0173 ± 0.0035 | 0.3857 ± 0.0093 | 0.3784 ± 0.0031 | 0.3675 ± 0.0061 | 1.1293 ± 0.0164 | 0.2178 ± 0.0243 | 1.0000 |
| 61987014244890.pth | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 40 | 400.1 ± 26.9 | 0.1154 ± 0.0276 | 0.1783 ± 0.0537 | 0.9017 ± 0.0219 | 0.0000 ± 0.0000 | 143.3 ± 24.7 | 18.6377 ± 0.1521 | 783.6 ± 9.0 | 0.9999 ± 0.0001 | 1.0207 ± 0.0045 | 0.3844 ± 0.0090 | 0.3643 ± 0.0043 | 0.3299 ± 0.0078 | 1.1179 ± 0.0175 | 0.1999 ± 0.0254 | 1.0000 |
| 596128222770811.pth | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | ojmb_base_v2 | 40 | 403.9 ± 26.5 | 0.1271 ± 0.0307 | 0.1908 ± 0.0551 | 0.8933 ± 0.0235 | 0.0000 ± 0.0000 | 200.5 ± 32.5 | 25.2733 ± 0.1521 | 743.8 ± 40.1 | 0.9999 ± 0.0002 | 1.0226 ± 0.0052 | 0.2765 ± 0.0089 | 0.3643 ± 0.0039 | 0.3586 ± 0.0071 | 1.1182 ± 0.0170 | 0.2015 ± 0.0263 | 1.0000 |
| 611250957417164.pth | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 40 | 405.3 ± 27.5 | 0.1300 ± 0.0293 | 0.1940 ± 0.0561 | 0.8905 ± 0.0228 | 0.0000 ± 0.0000 | 148.2 ± 23.1 | 31.5256 ± 0.1521 | 570.4 ± 5.3 | 1.0000 ± 0.0000 | 1.0157 ± 0.0028 | 0.3779 ± 0.0102 | 0.3710 ± 0.0033 | 0.3479 ± 0.0070 | 1.1182 ± 0.0154 | 0.2013 ± 0.0234 | 1.0000 |

## data/batching100/instances

Mean ± 95% CI half-width.

| Model | Run | Repr. | n | Makespan | RE (CP-SAT) | RE (LB) | Score | Viol./step | ms/decision | GPU peak MB | RSS MB | Action distinct | Structure gain | Eff. rank | Heterophily (emb) | Heterophily (feat) | Batch size | Batched ops | Feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 814023052835086.pth | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | ojmb_node_v2 | 100 | 405.3 ± 15.5 | 0.1356 ± 0.0188 | 0.2049 ± 0.0358 | 0.8864 ± 0.0141 | 0.0000 ± 0.0000 | 87.5710 ± 4.9033 | 49.8728 ± 0.0895 | 1351.9 ± 1.0 | 0.9995 ± 0.0005 | 1.0155 ± 0.0018 | 0.3835 ± 0.0059 | 0.3801 ± 0.0017 | 0.3654 ± 0.0041 | 1.1131 ± 0.0098 | 0.1946 ± 0.0146 | 1.0000 |
| 801911654859808.pth | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 100 | 402.5 ± 14.7 | 0.1294 ± 0.0192 | 0.1962 ± 0.0320 | 0.8916 ± 0.0144 | 0.0000 ± 0.0000 | 58.8236 ± 0.8248 | 37.6144 ± 0.0891 | 1309.8 ± 11.9 | 0.9997 ± 0.0004 | 1.0170 ± 0.0021 | 0.3153 ± 0.0053 | 0.3347 ± 0.0026 | 0.3334 ± 0.0046 | 1.1224 ± 0.0098 | 0.2071 ± 0.0146 | 1.0000 |
| 935685383141427.pth | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | ojmb_base_v2 | 100 | 401.7 ± 14.7 | 0.1263 ± 0.0173 | 0.1945 ± 0.0336 | 0.8930 ± 0.0134 | 0.0000 ± 0.0000 | 54.0763 ± 0.8691 | 62.0913 ± 0.0891 | 1242.6 ± 0.4 | 0.9998 ± 0.0003 | 1.0196 ± 0.0026 | 0.2838 ± 0.0059 | 0.3623 ± 0.0023 | 0.3617 ± 0.0039 | 1.1201 ± 0.0098 | 0.2044 ± 0.0143 | 1.0000 |
| 149005691968570.pth | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 100 | 400.9 ± 14.5 | 0.1249 ± 0.0185 | 0.1929 ± 0.0341 | 0.8949 ± 0.0144 | 0.0000 ± 0.0000 | 46.2159 ± 0.9336 | 66.6586 ± 5.9392 | 922.6 ± 67.8 | 0.9999 ± 0.0001 | 1.0128 ± 0.0016 | 0.2858 ± 0.0053 | 0.3623 ± 0.0025 | 0.3462 ± 0.0039 | 1.1172 ± 0.0092 | 0.1998 ± 0.0136 | 1.0000 |
| 38030729443917.pth | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | ojmb_node_v2 | 100 | 400.4 ± 14.4 | 0.1230 ± 0.0172 | 0.1903 ± 0.0325 | 0.8957 ± 0.0134 | 0.0000 ± 0.0000 | 88.1322 ± 1.1187 | 91.7487 ± 0.0895 | 562.8 ± 0.4 | 0.9997 ± 0.0004 | 1.0120 ± 0.0017 | 0.3953 ± 0.0054 | 0.3891 ± 0.0019 | 0.3644 ± 0.0039 | 1.1186 ± 0.0101 | 0.2014 ± 0.0145 | 1.0000 |
| 603361675692974.pth | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | ojmb_edge_v2 | 100 | 402.8 ± 14.0 | 0.1309 ± 0.0161 | 0.1989 ± 0.0327 | 0.8887 ± 0.0123 | 0.0000 ± 0.0000 | 65.7153 ± 1.1185 | 139.8 ± 0.1 | 558.5 ± 7.6 | 0.9996 ± 0.0006 | 1.0148 ± 0.0019 | 0.2629 ± 0.0045 | 0.3336 ± 0.0028 | 0.3245 ± 0.0040 | 1.0863 ± 0.0093 | 0.1503 ± 0.0145 | 1.0000 |
| 57920169926805.pth | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | ojmb_base_v2 | 100 | 398.6 ± 14.2 | 0.1177 ± 0.0157 | 0.1848 ± 0.0316 | 0.8990 ± 0.0122 | 0.0000 ± 0.0000 | 61.4606 ± 1.0242 | 52.7798 ± 0.0891 | 521.2 ± 0.9 | 0.9998 ± 0.0001 | 1.0164 ± 0.0026 | 0.2145 ± 0.0043 | 0.3639 ± 0.0025 | 0.3576 ± 0.0041 | 1.1115 ± 0.0102 | 0.1895 ± 0.0153 | 1.0000 |
| 255475133880190.pth | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | ojmb_feat_v2 | 100 | 401.5 ± 14.6 | 0.1258 ± 0.0165 | 0.1929 ± 0.0313 | 0.8929 ± 0.0126 | 0.0000 ± 0.0000 | 89.1659 ± 6.0400 | 95.5057 ± 0.0891 | 498.6 ± 1.1 | 0.9995 ± 0.0007 | 1.0110 ± 0.0015 | 0.2753 ± 0.0054 | 0.3613 ± 0.0024 | 0.3455 ± 0.0040 | 1.1128 ± 0.0106 | 0.1914 ± 0.0156 | 1.0000 |
| 135502049729475.pth | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | ojmb_node_v2 | 100 | 408.9 ± 14.6 | 0.1479 ± 0.0209 | 0.2170 ± 0.0354 | 0.8781 ± 0.0153 | 0.0000 ± 0.0000 | 250.9 ± 19.8 | 93.8140 ± 6.0712 | 502.9 ± 33.2 | 1.0000 ± 0.0000 | 1.0154 ± 0.0019 | 0.3869 ± 0.0057 | 0.3780 ± 0.0018 | 0.3684 ± 0.0039 | 1.1251 ± 0.0088 | 0.2124 ± 0.0128 | 1.0000 |
| 61987014244890.pth | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 100 | 402.4 ± 15.5 | 0.1271 ± 0.0185 | 0.1949 ± 0.0334 | 0.8931 ± 0.0143 | 0.0000 ± 0.0000 | 192.2 ± 23.7 | 22.1127 ± 0.0884 | 783.9 ± 5.3 | 0.9999 ± 0.0001 | 1.0188 ± 0.0023 | 0.3867 ± 0.0057 | 0.3639 ± 0.0025 | 0.3316 ± 0.0046 | 1.1176 ± 0.0103 | 0.1995 ± 0.0146 | 1.0000 |
| 596128222770811.pth | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | ojmb_base_v2 | 100 | 401.9 ± 14.6 | 0.1266 ± 0.0168 | 0.1940 ± 0.0317 | 0.8925 ± 0.0132 | 0.0000 ± 0.0000 | 147.2 ± 15.0 | 28.3552 ± 0.0884 | 542.1 ± 6.3 | 0.9999 ± 0.0001 | 1.0212 ± 0.0026 | 0.2778 ± 0.0055 | 0.3638 ± 0.0022 | 0.3595 ± 0.0042 | 1.1171 ± 0.0093 | 0.1999 ± 0.0137 | 1.0000 |
| 611250957417164.pth | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 100 | 402.2 ± 14.9 | 0.1278 ± 0.0178 | 0.1956 ± 0.0331 | 0.8921 ± 0.0139 | 0.0000 ± 0.0000 | 119.7 ± 9.9 | 33.5178 ± 0.9496 | 586.0 ± 11.4 | 1.0000 ± 0.0000 | 1.0138 ± 0.0017 | 0.3807 ± 0.0064 | 0.3706 ± 0.0019 | 0.3498 ± 0.0041 | 1.1180 ± 0.0097 | 0.2004 ± 0.0141 | 1.0000 |

## Generalization to unseen sizes

Gap = RE (LB) on the folder minus RE (LB) on `data/batching/instances`.

| Run | Folder | Jobs | Machines | In training range | RE (CP-SAT) | RE (LB) | Score | Gap |
|---|---|---|---|---|---|---|---|---|
| d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1300 | 0.1950 | 0.8908 | 0.0000 |
| d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1356 | 0.2049 | 0.8864 | 0.0099 |
| d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1283 | 0.1919 | 0.8942 | 0.0000 |
| d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1294 | 0.1962 | 0.8916 | 0.0043 |
| d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1183 | 0.1815 | 0.8989 | 0.0000 |
| d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1263 | 0.1945 | 0.8930 | 0.0130 |
| d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1123 | 0.1751 | 0.9043 | 0.0000 |
| d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1249 | 0.1929 | 0.8949 | 0.0178 |
| d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1252 | 0.1878 | 0.8944 | 0.0000 |
| d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1230 | 0.1903 | 0.8957 | 0.0025 |
| d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1376 | 0.2023 | 0.8833 | 0.0000 |
| d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1309 | 0.1989 | 0.8887 | -0.0034 |
| d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1135 | 0.1757 | 0.9014 | 0.0000 |
| d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1177 | 0.1848 | 0.8990 | 0.0091 |
| d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1273 | 0.1905 | 0.8923 | 0.0000 |
| d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1258 | 0.1929 | 0.8929 | 0.0024 |
| d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1412 | 0.2045 | 0.8834 | 0.0000 |
| d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1479 | 0.2170 | 0.8781 | 0.0126 |
| d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1154 | 0.1783 | 0.9017 | 0.0000 |
| d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1271 | 0.1949 | 0.8931 | 0.0166 |
| d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1271 | 0.1908 | 0.8933 | 0.0000 |
| d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1266 | 0.1940 | 0.8925 | 0.0032 |
| d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | data/batching/instances | 8-10 | 5-10 | 1.00 | 0.1300 | 0.1940 | 0.8905 | 0.0000 |
| d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | data/batching100/instances | 8-10 | 5-10 | 1.00 | 0.1278 | 0.1956 | 0.8921 | 0.0016 |

## Paired comparisons between models

Wilcoxon signed-rank on the same instances; negative mean diff = model A lower.

| Folder | Metric | Run A | Run B | n | Mean diff | p | Significant | Cohen's d | Rank-biserial | n needed |
|---|---|---|---|---|---|---|---|---|---|---|
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 40 | 1.8750 | 0.4913 | no | 0.0598 | 0.1333 | 2199 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 40 | 0.0031 | 0.5665 | no | 0.0346 | 0.1111 | 6544 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 40 | -0.0034 | 0.4915 | no | -0.0591 | -0.1333 | 2246 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 5.2000 | 0.2959 | no | 0.2047 | 0.1997 | 189 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 0.0135 | 0.3072 | no | 0.1844 | 0.1952 | 232 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | -0.0081 | 0.3147 | no | -0.1598 | -0.1922 | 309 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 7.4000 | 0.0967 | no | 0.3208 | 0.3090 | 78 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 0.0199 | 0.0911 | no | 0.3184 | 0.3144 | 79 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | -0.0135 | 0.0805 | no | -0.3254 | -0.3252 | 76 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 3.5750 | 0.9146 | no | 0.1268 | -0.0214 | 489 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 0.0072 | 0.8652 | no | 0.0950 | -0.0339 | 872 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -0.0036 | 0.9786 | no | -0.0767 | 0.0053 | 1335 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -1.3750 | 0.6959 | no | -0.0610 | -0.0718 | 2114 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -0.0073 | 0.6352 | no | -0.1073 | -0.0872 | 683 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | 0.0075 | 0.5030 | no | 0.1556 | 0.1231 | 326 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 7.1250 | 0.1505 | no | 0.2730 | 0.2641 | 107 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0193 | 0.1282 | no | 0.2637 | 0.2795 | 114 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0106 | 0.1759 | no | -0.2134 | -0.2487 | 174 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 1.7250 | 0.8789 | no | 0.0741 | 0.0283 | 1431 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0045 | 0.8904 | no | 0.0675 | 0.0256 | 1722 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0015 | 0.8675 | no | -0.0309 | -0.0310 | 8213 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -2.4000 | 0.4583 | no | -0.0705 | -0.1480 | 1582 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0095 | 0.4265 | no | -0.1000 | -0.1586 | 786 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0074 | 0.5376 | no | 0.1208 | 0.1230 | 540 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 5.6500 | 0.0768 | no | 0.2790 | 0.3429 | 102 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0167 | 0.0619 | no | 0.2919 | 0.3619 | 94 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0109 | 0.0596 | no | -0.2815 | -0.3651 | 101 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 1.8250 | 0.6188 | no | 0.0623 | 0.0902 | 2021 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0042 | 0.5900 | no | 0.0502 | 0.1000 | 3117 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0025 | 0.5627 | no | -0.0433 | -0.1073 | 4183 |
| data/batching/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.4500 | 0.8374 | no | 0.0225 | 0.0403 | 15541 |
| data/batching/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0010 | 0.9183 | no | 0.0174 | 0.0202 | 25797 |
| data/batching/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0003 | 0.8845 | no | 0.0070 | -0.0286 | 159744 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 3.3250 | 0.8221 | no | 0.1205 | -0.0418 | 542 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 0.0104 | 0.9307 | no | 0.1246 | -0.0162 | 507 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | -0.0047 | 0.9711 | no | -0.0853 | 0.0067 | 1081 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 5.5250 | 0.3878 | no | 0.2303 | 0.1697 | 149 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 0.0168 | 0.3740 | no | 0.2316 | 0.1748 | 148 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | -0.0101 | 0.4070 | no | -0.2186 | -0.1630 | 166 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 1.7000 | 0.7844 | no | 0.0595 | -0.0538 | 2222 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 0.0041 | 0.7005 | no | 0.0489 | -0.0756 | 3283 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -0.0002 | 0.6629 | no | -0.0035 | 0.0857 | 630430 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -3.2500 | 0.2773 | no | -0.0915 | -0.2048 | 938 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -0.0104 | 0.2675 | no | -0.0978 | -0.2091 | 822 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | 0.0109 | 0.1818 | no | 0.1669 | 0.2518 | 283 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 5.2500 | 0.3906 | no | 0.1908 | 0.1577 | 217 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0162 | 0.3644 | no | 0.2002 | 0.1667 | 197 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0072 | 0.4428 | no | -0.1300 | -0.1410 | 466 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.1500 | 0.6782 | no | -0.0058 | -0.0782 | 230406 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0014 | 0.7005 | no | 0.0193 | -0.0725 | 21026 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0019 | 0.6782 | no | 0.0362 | 0.0782 | 5993 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -4.2750 | 0.3923 | no | -0.2003 | -0.1681 | 197 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0126 | 0.3879 | no | -0.1985 | -0.1697 | 201 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0108 | 0.3090 | no | 0.2389 | 0.2000 | 139 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 3.7750 | 0.9075 | no | 0.1258 | 0.0232 | 497 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0136 | 0.8372 | no | 0.1565 | 0.0410 | 322 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0075 | 0.7956 | no | -0.1328 | -0.0517 | 446 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0500 | 0.7854 | no | -0.0019 | -0.0500 | 2086588 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0011 | 0.9111 | no | 0.0145 | -0.0205 | 37546 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0009 | 0.7482 | no | 0.0169 | 0.0590 | 27418 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -1.4250 | 0.6550 | no | -0.0506 | -0.0891 | 3069 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0021 | 0.6746 | no | -0.0250 | -0.0838 | 12540 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0037 | 0.6232 | no | 0.0682 | 0.0980 | 1690 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 2.2000 | 0.4673 | no | 0.1127 | 0.1429 | 620 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 0.0064 | 0.5104 | no | 0.1088 | 0.1294 | 664 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | -0.0054 | 0.4995 | no | -0.1195 | -0.1328 | 551 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -1.6250 | 0.7827 | no | -0.0650 | -0.0500 | 1862 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -0.0063 | 0.8036 | no | -0.0857 | -0.0451 | 1070 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 0.0045 | 0.7047 | no | 0.0872 | 0.0707 | 1035 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -6.5750 | 0.2410 | no | -0.2619 | -0.2154 | 116 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -0.0208 | 0.2194 | no | -0.2746 | -0.2256 | 106 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | 0.0156 | 0.1803 | no | 0.2887 | 0.2462 | 96 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 1.9250 | 0.6006 | no | 0.0986 | 0.0962 | 809 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0058 | 0.5863 | no | 0.1039 | 0.1000 | 729 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0024 | 0.7695 | no | -0.0583 | -0.0538 | 2313 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -3.4750 | 0.2049 | no | -0.1622 | -0.2390 | 300 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0090 | 0.2246 | no | -0.1420 | -0.2290 | 391 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0067 | 0.2246 | no | 0.1447 | 0.2290 | 376 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -7.6000 | 0.2831 | no | -0.2376 | -0.1997 | 140 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0230 | 0.2931 | no | -0.2453 | -0.1957 | 132 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0156 | 0.2998 | no | 0.2440 | 0.1930 | 133 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.4500 | 0.6892 | no | 0.0202 | 0.0754 | 19153 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0032 | 0.7005 | no | 0.0491 | 0.0725 | 3253 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0028 | 0.5923 | no | -0.0565 | -0.1010 | 2457 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -3.3750 | 0.5769 | no | -0.1441 | -0.1066 | 379 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0093 | 0.5824 | no | -0.1337 | -0.1051 | 440 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0057 | 0.6714 | no | 0.1132 | 0.0811 | 614 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -4.7500 | 0.8348 | no | -0.2044 | -0.0378 | 189 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0125 | 0.7217 | no | -0.1838 | -0.0646 | 234 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0084 | 0.7750 | no | 0.1694 | 0.0537 | 275 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -3.8250 | 0.2874 | no | -0.1899 | -0.2006 | 219 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | -0.0127 | 0.2875 | no | -0.2106 | -0.2006 | 179 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 40 | 0.0099 | 0.2363 | no | 0.2278 | 0.2233 | 153 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -8.7750 | 0.0387 | yes | -0.3683 | -0.3898 | 59 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -0.0272 | 0.0367 | yes | -0.3828 | -0.3940 | 55 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | 0.0210 | 0.0190 | yes | 0.4301 | 0.4424 | 44 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.2750 | 0.9018 | no | -0.0132 | 0.0229 | 44768 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0006 | 0.9364 | no | -0.0091 | 0.0148 | 93769 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0029 | 0.9711 | no | 0.0635 | 0.0067 | 1949 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -5.6750 | 0.0853 | no | -0.2621 | -0.3288 | 116 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0153 | 0.0868 | no | -0.2438 | -0.3273 | 134 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0120 | 0.0840 | no | 0.2623 | 0.3303 | 116 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -9.8000 | 0.0410 | yes | -0.4080 | -0.4017 | 49 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0294 | 0.0362 | yes | -0.4013 | -0.4118 | 50 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0209 | 0.0268 | yes | 0.4193 | 0.4353 | 46 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -1.7500 | 0.8107 | no | -0.0862 | -0.0471 | 1059 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0032 | 0.9251 | no | -0.0546 | -0.0185 | 2630 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0026 | 0.8980 | no | 0.0635 | 0.0252 | 1949 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -5.5750 | 0.1489 | no | -0.2772 | -0.2686 | 104 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0157 | 0.1617 | no | -0.2473 | -0.2605 | 130 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0110 | 0.1450 | no | 0.2454 | 0.2713 | 132 |
| data/batching/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -6.9500 | 0.0641 | no | -0.3184 | -0.3587 | 79 |
| data/batching/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0189 | 0.0523 | no | -0.3049 | -0.3762 | 86 |
| data/batching/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0138 | 0.0642 | no | 0.3180 | 0.3587 | 79 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -4.9500 | 0.3646 | no | -0.1790 | -0.1687 | 246 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | -0.0145 | 0.3422 | no | -0.1782 | -0.1768 | 249 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 40 | 0.0111 | 0.2259 | no | 0.2057 | 0.2254 | 187 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 3.5500 | 0.6450 | no | 0.1490 | 0.0846 | 355 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0121 | 0.5485 | no | 0.1736 | 0.1103 | 262 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0070 | 0.6252 | no | -0.1329 | -0.0897 | 446 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -1.8500 | 0.7686 | no | -0.0588 | -0.0555 | 2273 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0027 | 0.8860 | no | -0.0295 | -0.0270 | 9049 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0021 | 0.7343 | no | 0.0333 | 0.0640 | 7082 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -5.9750 | 0.4551 | no | -0.2085 | -0.1408 | 182 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0167 | 0.5020 | no | -0.1964 | -0.1266 | 205 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0110 | 0.4644 | no | 0.1877 | 0.1380 | 224 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 2.0750 | 0.1412 | no | 0.0834 | 0.2891 | 1131 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0095 | 0.1099 | no | 0.1385 | 0.3143 | 411 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0073 | 0.1392 | no | -0.1522 | -0.2908 | 340 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -1.7500 | 0.6793 | no | -0.0628 | -0.0769 | 1993 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0030 | 0.7552 | no | -0.0359 | -0.0580 | 6086 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0011 | 0.7552 | no | 0.0181 | 0.0580 | 23999 |
| data/batching/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -3.1250 | 0.8698 | no | -0.1268 | -0.0317 | 489 |
| data/batching/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0062 | 0.8570 | no | -0.0881 | -0.0349 | 1012 |
| data/batching/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0039 | 0.9608 | no | 0.0814 | 0.0095 | 1186 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 8.5000 | 0.0664 | no | 0.3637 | 0.3329 | 61 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | 0.0266 | 0.0554 | no | 0.3874 | 0.3476 | 54 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 40 | -0.0181 | 0.0451 | yes | -0.3893 | -0.3634 | 53 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 3.1000 | 0.4366 | no | 0.1078 | 0.1486 | 677 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0118 | 0.3875 | no | 0.1370 | 0.1652 | 420 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0090 | 0.3790 | no | -0.1523 | -0.1682 | 340 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -1.0250 | 0.9019 | no | -0.0278 | 0.0229 | 10169 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0022 | 0.8334 | no | -0.0204 | 0.0391 | 18786 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0001 | 0.7997 | no | -0.0012 | -0.0472 | 5652968 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 7.0250 | 0.0816 | no | 0.2824 | 0.3159 | 100 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0240 | 0.0636 | no | 0.3225 | 0.3366 | 77 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0184 | 0.0394 | yes | -0.3534 | -0.3732 | 64 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 3.2000 | 0.5213 | no | 0.1031 | 0.1209 | 740 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0115 | 0.5214 | no | 0.1247 | 0.1209 | 507 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0100 | 0.4024 | no | -0.1607 | -0.1579 | 306 |
| data/batching/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 1.8250 | 0.6508 | no | 0.0796 | 0.0853 | 1240 |
| data/batching/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0083 | 0.5512 | no | 0.1196 | 0.1124 | 550 |
| data/batching/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0072 | 0.4552 | no | -0.1465 | -0.1408 | 367 |
| data/batching/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -5.4000 | 0.1510 | no | -0.2154 | -0.2672 | 171 |
| data/batching/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | -0.0148 | 0.1821 | no | -0.2064 | -0.2483 | 186 |
| data/batching/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 40 | 0.0091 | 0.2097 | no | 0.1748 | 0.2335 | 258 |
| data/batching/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -9.5250 | 0.1066 | no | -0.3020 | -0.2927 | 88 |
| data/batching/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0288 | 0.0945 | no | -0.3201 | -0.3049 | 78 |
| data/batching/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0180 | 0.1088 | no | 0.2887 | 0.2927 | 96 |
| data/batching/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -1.4750 | 0.7399 | no | -0.0610 | -0.0626 | 2108 |
| data/batching/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0026 | 0.8268 | no | -0.0375 | -0.0413 | 5581 |
| data/batching/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0003 | 0.8860 | no | -0.0066 | 0.0270 | 181448 |
| data/batching/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -5.3000 | 0.1066 | no | -0.2490 | -0.2927 | 128 |
| data/batching/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0151 | 0.1214 | no | -0.2524 | -0.2829 | 125 |
| data/batching/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0081 | 0.1787 | no | 0.1810 | 0.2463 | 241 |
| data/batching/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -6.6750 | 0.1314 | no | -0.2756 | -0.2807 | 105 |
| data/batching/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0183 | 0.1190 | no | -0.2614 | -0.2901 | 116 |
| data/batching/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0109 | 0.1798 | no | 0.2142 | 0.2497 | 173 |
| data/batching/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -4.1250 | 0.4083 | no | -0.1361 | -0.1500 | 425 |
| data/batching/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | -0.0140 | 0.3502 | no | -0.1613 | -0.1695 | 303 |
| data/batching/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 40 | 0.0089 | 0.4762 | no | 0.1431 | 0.1317 | 385 |
| data/batching/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 3.9250 | 0.2214 | no | 0.1983 | 0.2403 | 201 |
| data/batching/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0122 | 0.2089 | no | 0.1982 | 0.2471 | 201 |
| data/batching/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0094 | 0.1687 | no | -0.2129 | -0.2706 | 175 |
| data/batching/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.1000 | 0.6562 | no | 0.0041 | 0.0839 | 462393 |
| data/batching/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0003 | 0.6454 | no | -0.0045 | 0.0868 | 386235 |
| data/batching/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0010 | 0.6563 | no | -0.0196 | -0.0839 | 20471 |
| data/batching/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -1.2750 | 0.9319 | no | -0.0573 | 0.0168 | 2394 |
| data/batching/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0035 | 0.9523 | no | -0.0533 | 0.0118 | 2768 |
| data/batching/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0018 | 0.7779 | no | 0.0367 | -0.0555 | 5827 |
| data/batching/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 8.0500 | 0.1122 | no | 0.2455 | 0.2955 | 132 |
| data/batching/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | 0.0262 | 0.0968 | no | 0.2767 | 0.3090 | 104 |
| data/batching/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 40 | -0.0183 | 0.0884 | no | -0.2884 | -0.3171 | 96 |
| data/batching/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 4.2250 | 0.4222 | no | 0.1574 | 0.1474 | 318 |
| data/batching/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0137 | 0.3946 | no | 0.1725 | 0.1564 | 265 |
| data/batching/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0099 | 0.3570 | no | -0.1794 | -0.1692 | 245 |
| data/batching/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 2.8500 | 0.3788 | no | 0.0909 | 0.1682 | 952 |
| data/batching/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0105 | 0.3622 | no | 0.1177 | 0.1742 | 568 |
| data/batching/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0071 | 0.4321 | no | -0.1154 | -0.1502 | 591 |
| data/batching/instances | makespan | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -3.8250 | 0.3684 | no | -0.1390 | -0.1673 | 408 |
| data/batching/instances | relative_error_lb | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | -0.0125 | 0.3348 | no | -0.1506 | -0.1795 | 348 |
| data/batching/instances | scheduling_score | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 40 | 0.0084 | 0.3276 | no | 0.1459 | 0.1822 | 370 |
| data/batching/instances | makespan | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -5.2000 | 0.0653 | no | -0.2939 | -0.3571 | 92 |
| data/batching/instances | relative_error_lb | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0157 | 0.0574 | no | -0.2904 | -0.3683 | 95 |
| data/batching/instances | scheduling_score | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0112 | 0.0533 | no | 0.3014 | 0.3746 | 88 |
| data/batching/instances | makespan | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -1.3750 | 0.8454 | no | -0.0490 | -0.0354 | 3270 |
| data/batching/instances | relative_error_lb | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | -0.0032 | 0.8297 | no | -0.0389 | -0.0390 | 5198 |
| data/batching/instances | scheduling_score | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 40 | 0.0028 | 0.8088 | no | 0.0479 | 0.0439 | 3425 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | 2.7600 | 0.3321 | no | 0.0911 | 0.1177 | 948 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | 0.0087 | 0.3292 | no | 0.0985 | 0.1184 | 810 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | -0.0051 | 0.3579 | no | -0.0877 | -0.1116 | 1022 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 3.6000 | 0.2186 | no | 0.1456 | 0.1469 | 372 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.0104 | 0.1993 | no | 0.1424 | 0.1533 | 389 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | -0.0065 | 0.2372 | no | -0.1279 | -0.1412 | 481 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 4.3700 | 0.2251 | no | 0.1749 | 0.1456 | 258 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0120 | 0.2043 | no | 0.1661 | 0.1524 | 286 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0084 | 0.1693 | no | -0.1727 | -0.1650 | 265 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 4.9400 | 0.3219 | no | 0.1822 | 0.1223 | 238 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 0.0145 | 0.2939 | no | 0.1862 | 0.1296 | 228 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | -0.0092 | 0.2675 | no | -0.1777 | -0.1369 | 250 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 2.5400 | 0.5246 | no | 0.1004 | 0.0740 | 780 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 0.0060 | 0.5889 | no | 0.0799 | 0.0629 | 1231 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.0022 | 0.6362 | no | -0.0429 | -0.0550 | 4265 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 6.7400 | 0.0197 | yes | 0.2318 | 0.2741 | 148 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0201 | 0.0163 | yes | 0.2385 | 0.2824 | 140 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0126 | 0.0317 | yes | -0.2176 | -0.2526 | 167 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 3.7700 | 0.4150 | no | 0.1435 | 0.0953 | 383 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0120 | 0.3394 | no | 0.1547 | 0.1117 | 330 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.0065 | 0.3770 | no | -0.1200 | -0.1033 | 546 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -3.5600 | 0.1835 | no | -0.1197 | -0.1597 | 549 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0122 | 0.1842 | no | -0.1409 | -0.1594 | 397 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0084 | 0.1842 | no | 0.1449 | 0.1594 | 375 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 2.8800 | 0.2669 | no | 0.1060 | 0.1340 | 701 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0100 | 0.2213 | no | 0.1269 | 0.1476 | 489 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0066 | 0.2053 | no | -0.1279 | -0.1529 | 482 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 3.4200 | 0.2825 | no | 0.1254 | 0.1270 | 501 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0109 | 0.2342 | no | 0.1365 | 0.1406 | 423 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0061 | 0.2468 | no | -0.1115 | -0.1368 | 633 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 3.0700 | 0.4303 | no | 0.1199 | 0.0968 | 547 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0093 | 0.4781 | no | 0.1214 | 0.0871 | 534 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0057 | 0.4640 | no | -0.1076 | -0.0899 | 680 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.8400 | 0.4993 | no | 0.0287 | -0.0798 | 9542 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.0016 | 0.4749 | no | 0.0184 | -0.0844 | 23115 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | -0.0014 | 0.5626 | no | -0.0232 | 0.0684 | 14611 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 1.6100 | 0.4502 | no | 0.0618 | 0.0921 | 2056 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0032 | 0.4983 | no | 0.0406 | 0.0826 | 4757 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0033 | 0.5009 | no | -0.0621 | -0.0821 | 2037 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 2.1800 | 0.7927 | no | 0.0689 | -0.0316 | 1656 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 0.0058 | 0.7377 | no | 0.0630 | -0.0402 | 1980 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | -0.0041 | 0.7942 | no | -0.0643 | 0.0313 | 1900 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.2200 | 0.4806 | no | -0.0063 | -0.0829 | 200350 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.0027 | 0.4278 | no | -0.0262 | -0.0932 | 11468 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 0.0029 | 0.4604 | no | 0.0408 | 0.0868 | 4715 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 3.9800 | 0.2647 | no | 0.1278 | 0.1291 | 482 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0114 | 0.2166 | no | 0.1247 | 0.1430 | 507 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0074 | 0.2935 | no | -0.1188 | -0.1216 | 558 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 1.0100 | 0.9615 | no | 0.0391 | -0.0057 | 5148 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0033 | 0.9349 | no | 0.0431 | -0.0096 | 4235 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.0013 | 0.9055 | no | -0.0244 | 0.0140 | 13188 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -6.3200 | 0.0833 | no | -0.2077 | -0.2090 | 184 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0209 | 0.0789 | no | -0.2271 | -0.2121 | 154 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0135 | 0.0711 | no | 0.2211 | 0.2179 | 162 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.1200 | 0.7001 | no | 0.0041 | -0.0475 | 469087 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0013 | 0.7159 | no | 0.0147 | -0.0449 | 36276 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0015 | 0.8159 | no | -0.0259 | 0.0287 | 11692 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.6600 | 0.9869 | no | 0.0254 | -0.0019 | 12154 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0022 | 0.8809 | no | 0.0278 | 0.0176 | 10179 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0010 | 0.9417 | no | -0.0171 | -0.0086 | 26739 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.3100 | 0.8661 | no | 0.0101 | 0.0207 | 76563 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0006 | 0.9238 | no | 0.0064 | 0.0117 | 191794 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0005 | 0.9106 | no | -0.0088 | -0.0138 | 101781 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.7700 | 0.7445 | no | 0.0354 | 0.0402 | 6280 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0016 | 0.7638 | no | 0.0233 | 0.0371 | 14433 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0019 | 0.7285 | no | -0.0392 | -0.0428 | 5100 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 1.3400 | 0.8746 | no | 0.0526 | -0.0186 | 2840 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 0.0042 | 0.9423 | no | 0.0557 | -0.0086 | 2533 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | -0.0027 | 0.8966 | no | -0.0505 | 0.0154 | 3084 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -1.0600 | 0.7907 | no | -0.0430 | -0.0314 | 4256 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.0044 | 0.7665 | no | -0.0576 | -0.0351 | 2365 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 0.0043 | 0.6033 | no | 0.0785 | 0.0614 | 1276 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 3.1400 | 0.1964 | no | 0.1447 | 0.1534 | 377 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0098 | 0.1652 | no | 0.1539 | 0.1648 | 333 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0060 | 0.2587 | no | -0.1290 | -0.1342 | 473 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.1700 | 0.7300 | no | 0.0071 | -0.0410 | 156102 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0017 | 0.7817 | no | 0.0237 | -0.0329 | 13956 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0001 | 0.7244 | no | 0.0019 | 0.0419 | 2167192 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -7.1600 | 0.0272 | yes | -0.2756 | -0.2610 | 105 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0225 | 0.0276 | yes | -0.2823 | -0.2603 | 100 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0149 | 0.0262 | yes | 0.2797 | 0.2627 | 102 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.7200 | 0.9782 | no | -0.0285 | 0.0033 | 9666 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0004 | 0.8916 | no | -0.0050 | 0.0164 | 311230 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0001 | 0.8062 | no | -0.0017 | -0.0295 | 2585375 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.1800 | 0.5736 | no | -0.0076 | 0.0676 | 135394 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0005 | 0.5030 | no | 0.0077 | 0.0804 | 132216 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0004 | 0.5487 | no | 0.0086 | -0.0720 | 105100 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.5300 | 0.7497 | no | -0.0229 | 0.0371 | 15024 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0011 | 0.7231 | no | -0.0152 | 0.0412 | 33813 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0009 | 0.6745 | no | 0.0174 | -0.0489 | 25935 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 0.5700 | 0.8471 | no | 0.0239 | 0.0231 | 13778 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | 0.0026 | 0.8092 | no | 0.0358 | 0.0290 | 6138 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | 100 | -0.0008 | 0.9503 | no | -0.0153 | -0.0075 | 33510 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -1.8300 | 0.4795 | no | -0.0687 | -0.0840 | 1662 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.0060 | 0.4429 | no | -0.0739 | -0.0912 | 1440 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 0.0062 | 0.3113 | no | 0.1089 | 0.1203 | 663 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 2.3700 | 0.2335 | no | 0.0949 | 0.1400 | 873 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0082 | 0.2264 | no | 0.1074 | 0.1422 | 682 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0041 | 0.3439 | no | -0.0768 | -0.1113 | 1332 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.6000 | 0.5086 | no | -0.0252 | -0.0798 | 12375 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0001 | 0.5188 | no | 0.0009 | -0.0779 | 9542175 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0020 | 0.4332 | no | 0.0398 | 0.0946 | 4950 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -7.9300 | 0.0013 | yes | -0.3415 | -0.3915 | 69 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0241 | 0.0012 | yes | -0.3461 | -0.3948 | 67 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0168 | 0.0013 | yes | 0.3512 | 0.3938 | 65 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -1.4900 | 0.6719 | no | -0.0630 | -0.0517 | 1979 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0020 | 0.8236 | no | -0.0284 | -0.0272 | 9741 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0018 | 0.7668 | no | 0.0382 | 0.0362 | 5367 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.9500 | 0.6120 | no | -0.0393 | -0.0602 | 5074 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0011 | 0.6455 | no | -0.0141 | -0.0546 | 39673 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0023 | 0.5884 | no | 0.0444 | 0.0643 | 3981 |
| data/batching100/instances | makespan | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -1.3000 | 0.3754 | no | -0.0502 | -0.1053 | 3111 |
| data/batching100/instances | relative_error_lb | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0027 | 0.3878 | no | -0.0340 | -0.1026 | 6800 |
| data/batching100/instances | scheduling_score | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0027 | 0.3685 | no | 0.0519 | 0.1068 | 2918 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -2.4000 | 0.5773 | no | -0.0864 | -0.0655 | 1053 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | -0.0086 | 0.4829 | no | -0.1029 | -0.0825 | 742 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | 100 | 0.0070 | 0.3765 | no | 0.1216 | 0.1040 | 532 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 1.8000 | 0.3657 | no | 0.0712 | 0.1063 | 1550 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0056 | 0.3283 | no | 0.0743 | 0.1149 | 1422 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0033 | 0.3885 | no | -0.0610 | -0.1014 | 2113 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -1.1700 | 0.9039 | no | -0.0435 | -0.0144 | 4154 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.0025 | 0.8496 | no | -0.0326 | -0.0226 | 7406 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0028 | 0.7317 | no | 0.0511 | 0.0410 | 3005 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -8.5000 | 0.0166 | yes | -0.3032 | -0.2816 | 87 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0267 | 0.0151 | yes | -0.3150 | -0.2857 | 81 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0176 | 0.0167 | yes | 0.3006 | 0.2814 | 88 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -2.0600 | 0.9823 | no | -0.0778 | -0.0027 | 1297 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0046 | 0.9471 | no | -0.0598 | 0.0081 | 2200 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0026 | 0.8547 | no | 0.0489 | -0.0222 | 3278 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -1.5200 | 0.7360 | no | -0.0550 | -0.0403 | 2592 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0037 | 0.7418 | no | -0.0442 | -0.0394 | 4026 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0031 | 0.6581 | no | 0.0525 | 0.0528 | 2847 |
| data/batching100/instances | makespan | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -1.8700 | 0.7446 | no | -0.0693 | -0.0389 | 1636 |
| data/batching100/instances | relative_error_lb | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0053 | 0.7216 | no | -0.0669 | -0.0426 | 1756 |
| data/batching100/instances | scheduling_score | d2.12_d3.8_batching_gat_L3_ojmb_node_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0035 | 0.7694 | no | 0.0661 | 0.0350 | 1799 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 4.2000 | 0.1311 | no | 0.1596 | 0.1774 | 310 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | 0.0141 | 0.0967 | no | 0.1738 | 0.1952 | 261 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | 100 | -0.0103 | 0.0949 | no | -0.1829 | -0.1963 | 236 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 1.2300 | 0.5848 | no | 0.0411 | 0.0642 | 4642 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0060 | 0.4626 | no | 0.0677 | 0.0863 | 1713 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.0042 | 0.5588 | no | -0.0669 | -0.0687 | 1754 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -6.1000 | 0.0963 | no | -0.1896 | -0.1965 | 220 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0181 | 0.1056 | no | -0.1880 | -0.1912 | 224 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0106 | 0.1584 | no | 0.1664 | 0.1667 | 285 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.3400 | 0.4072 | no | 0.0115 | 0.0954 | 59089 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0040 | 0.3221 | no | 0.0456 | 0.1141 | 3777 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0044 | 0.2773 | no | -0.0721 | -0.1251 | 1512 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.8800 | 0.7651 | no | 0.0311 | 0.0353 | 8098 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0049 | 0.6533 | no | 0.0585 | 0.0531 | 2299 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0039 | 0.6085 | no | -0.0659 | -0.0605 | 1811 |
| data/batching100/instances | makespan | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.5300 | 0.6156 | no | 0.0214 | 0.0587 | 17138 |
| data/batching100/instances | relative_error_lb | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0033 | 0.5022 | no | 0.0444 | 0.0785 | 3978 |
| data/batching100/instances | scheduling_score | d2.10_d3.6_batching_gat_L3_ojmb_edge_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0035 | 0.4773 | no | -0.0647 | -0.0831 | 1877 |
| data/batching100/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -2.9700 | 0.1907 | no | -0.1151 | -0.1538 | 594 |
| data/batching100/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | -0.0081 | 0.2278 | no | -0.1098 | -0.1418 | 653 |
| data/batching100/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | 100 | 0.0061 | 0.1871 | no | 0.1178 | 0.1551 | 567 |
| data/batching100/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -10.3000 | 0.0006 | yes | -0.3637 | -0.3981 | 61 |
| data/batching100/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0323 | 0.0004 | yes | -0.3788 | -0.4100 | 56 |
| data/batching100/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0209 | 0.0008 | yes | 0.3578 | 0.3898 | 63 |
| data/batching100/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -3.8600 | 0.3372 | no | -0.1452 | -0.1134 | 374 |
| data/batching100/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0101 | 0.3458 | no | -0.1321 | -0.1114 | 452 |
| data/batching100/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0059 | 0.4015 | no | 0.1107 | 0.0991 | 642 |
| data/batching100/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -3.3200 | 0.1413 | no | -0.1249 | -0.1729 | 504 |
| data/batching100/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0092 | 0.1365 | no | -0.1192 | -0.1750 | 554 |
| data/batching100/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0065 | 0.1752 | no | 0.1169 | 0.1594 | 576 |
| data/batching100/instances | makespan | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -3.6700 | 0.2927 | no | -0.1391 | -0.1250 | 407 |
| data/batching100/instances | relative_error_lb | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0108 | 0.2579 | no | -0.1386 | -0.1344 | 410 |
| data/batching100/instances | scheduling_score | d2.9_3.5_batching_gat_L3_ojmb_base_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0069 | 0.3167 | no | 0.1268 | 0.1189 | 490 |
| data/batching100/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -7.3300 | 0.0098 | yes | -0.2601 | -0.2988 | 118 |
| data/batching100/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | -0.0242 | 0.0066 | yes | -0.2978 | -0.3145 | 90 |
| data/batching100/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | 100 | 0.0148 | 0.0119 | yes | 0.2656 | 0.2913 | 113 |
| data/batching100/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.8900 | 0.8785 | no | -0.0401 | 0.0186 | 4883 |
| data/batching100/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0020 | 0.8500 | no | -0.0302 | 0.0230 | 8604 |
| data/batching100/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0002 | 0.6741 | no | -0.0038 | -0.0510 | 537941 |
| data/batching100/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.3500 | 0.8935 | no | -0.0156 | 0.0159 | 32232 |
| data/batching100/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0011 | 0.9564 | no | -0.0165 | 0.0065 | 28961 |
| data/batching100/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0003 | 0.8846 | no | 0.0072 | -0.0172 | 150202 |
| data/batching100/instances | makespan | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.7000 | 0.8319 | no | -0.0276 | 0.0255 | 10279 |
| data/batching100/instances | relative_error_lb | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0027 | 0.9194 | no | -0.0367 | 0.0122 | 5839 |
| data/batching100/instances | scheduling_score | d2.11_d3.7_batching_gat_L3_ojmb_feat_v2_s42 | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0008 | 0.7260 | no | 0.0143 | -0.0421 | 38299 |
| data/batching100/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 6.4400 | 0.0382 | yes | 0.2015 | 0.2424 | 195 |
| data/batching100/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | 0.0221 | 0.0258 | yes | 0.2361 | 0.2607 | 142 |
| data/batching100/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | 100 | -0.0150 | 0.0218 | yes | -0.2446 | -0.2683 | 133 |
| data/batching100/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 6.9800 | 0.0166 | yes | 0.2539 | 0.2816 | 123 |
| data/batching100/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0231 | 0.0132 | yes | 0.2746 | 0.2912 | 106 |
| data/batching100/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | -0.0145 | 0.0135 | yes | -0.2581 | -0.2904 | 119 |
| data/batching100/instances | makespan | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 6.6300 | 0.0157 | yes | 0.2318 | 0.2853 | 148 |
| data/batching100/instances | relative_error_lb | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0215 | 0.0137 | yes | 0.2522 | 0.2912 | 125 |
| data/batching100/instances | scheduling_score | d2.8_batching_gat_L1_ojmb_node_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0141 | 0.0160 | yes | -0.2482 | -0.2846 | 129 |
| data/batching100/instances | makespan | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.5400 | 0.9826 | no | 0.0199 | 0.0026 | 19843 |
| data/batching100/instances | relative_error_lb | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0009 | 1.0000 | no | 0.0113 | 0.0000 | 61705 |
| data/batching100/instances | scheduling_score | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | 100 | 0.0005 | 0.8711 | no | 0.0095 | 0.0196 | 87614 |
| data/batching100/instances | makespan | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.1900 | 0.7449 | no | 0.0079 | -0.0397 | 125309 |
| data/batching100/instances | relative_error_lb | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0007 | 0.7388 | no | -0.0093 | -0.0407 | 90081 |
| data/batching100/instances | scheduling_score | d2.6_batching_gat_L1_ojmb_edge_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0009 | 0.7296 | no | 0.0188 | 0.0422 | 22205 |
| data/batching100/instances | makespan | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.3500 | 0.9633 | no | -0.0129 | -0.0054 | 47475 |
| data/batching100/instances | relative_error_lb | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | -0.0016 | 0.9055 | no | -0.0201 | -0.0138 | 19519 |
| data/batching100/instances | scheduling_score | d2.5_batching_gat_L1_ojmb_base_v2_s42_steps | d2.7_batching_gat_L1_ojmb_feat_v2_s42_steps | 100 | 0.0004 | 0.8859 | no | 0.0071 | 0.0167 | 153909 |
