# Metrics report: batching_constraint:compare_d1

- created: 2026-11-29T15:03:36
- git: batching_constraint @ 2ba3fbc2 (uncommitted changes)
- device: cuda
- models file: candidate_models/model_params.json

## data/batching/instances

Mean ± 95% CI half-width.

| Model | Run | Repr. | n | Makespan | RE (CP-SAT) | RE (LB) | Score | Viol./step | ms/decision | GPU peak MB | RSS MB | Action distinct | Structure gain | Eff. rank | Heterophily (emb) | Heterophily (feat) | Batch size | Batched ops | Feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 814023052835086.pth | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | ojmb_node_v2 | 40 | 405.7 ± 28.8 | 0.1300 ± 0.0305 | 0.1950 ± 0.0599 | 0.8908 ± 0.0230 | 0.0000 ± 0.0000 | 44.9802 ± 0.7862 | 30.0212 ± 0.1538 | 1339.0 ± 1.5 | 0.9993 ± 0.0010 | 1.0168 ± 0.0034 | 0.3825 ± 0.0097 | 0.3805 ± 0.0028 | 0.3658 ± 0.0062 | 1.1111 ± 0.0151 | 0.1919 ± 0.0228 | 1.0000 |
| 801911654859808.pth | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 40 | 403.9 ± 26.4 | 0.1283 ± 0.0357 | 0.1919 ± 0.0583 | 0.8942 ± 0.0263 | 0.0000 ± 0.0000 | 74.3992 ± 6.4790 | 24.8771 ± 2.0323 | 1360.8 ± 0.9 | 0.9996 ± 0.0007 | 1.0187 ± 0.0040 | 0.3145 ± 0.0088 | 0.3350 ± 0.0045 | 0.3319 ± 0.0075 | 1.1215 ± 0.0185 | 0.2063 ± 0.0283 | 1.0000 |
| 935685383141427.pth | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | ojmb_base_v2 | 40 | 400.5 ± 25.8 | 0.1183 ± 0.0267 | 0.1815 ± 0.0534 | 0.8989 ± 0.0210 | 0.0000 ± 0.0000 | 53.5900 ± 1.1020 | 49.8921 ± 0.1532 | 998.5 ± 86.2 | 0.9995 ± 0.0009 | 1.0206 ± 0.0051 | 0.2812 ± 0.0096 | 0.3627 ± 0.0040 | 0.3627 ± 0.0064 | 1.1182 ± 0.0176 | 0.2013 ± 0.0268 | 1.0000 |
| 149005691968570.pth | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 40 | 398.3 ± 25.3 | 0.1123 ± 0.0278 | 0.1751 ± 0.0533 | 0.9043 ± 0.0222 | 0.0000 ± 0.0000 | 57.4578 ± 1.7725 | 74.3787 ± 0.1532 | 804.8 ± 0.7 | 0.9999 ± 0.0003 | 1.0150 ± 0.0029 | 0.2853 ± 0.0087 | 0.3629 ± 0.0042 | 0.3457 ± 0.0068 | 1.1234 ± 0.0161 | 0.2083 ± 0.0236 | 1.0000 |

## data/batching100/instances

Mean ± 95% CI half-width.

| Model | Run | Repr. | n | Makespan | RE (CP-SAT) | RE (LB) | Score | Viol./step | ms/decision | GPU peak MB | RSS MB | Action distinct | Structure gain | Eff. rank | Heterophily (emb) | Heterophily (feat) | Batch size | Batched ops | Feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 814023052835086.pth | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | ojmb_node_v2 | 100 | 405.3 ± 15.5 | 0.1356 ± 0.0188 | 0.2049 ± 0.0358 | 0.8864 ± 0.0141 | 0.0000 ± 0.0000 | 74.1626 ± 2.4742 | 49.8728 ± 0.0895 | 1350.5 ± 1.0 | 0.9995 ± 0.0005 | 1.0155 ± 0.0018 | 0.3835 ± 0.0059 | 0.3801 ± 0.0017 | 0.3654 ± 0.0041 | 1.1131 ± 0.0098 | 0.1946 ± 0.0146 | 1.0000 |
| 801911654859808.pth | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | ojmb_edge_v2 | 100 | 402.5 ± 14.7 | 0.1294 ± 0.0192 | 0.1962 ± 0.0320 | 0.8916 ± 0.0144 | 0.0000 ± 0.0000 | 61.6007 ± 1.7690 | 37.6144 ± 0.0891 | 1361.1 ± 0.5 | 0.9997 ± 0.0004 | 1.0170 ± 0.0021 | 0.3153 ± 0.0053 | 0.3347 ± 0.0026 | 0.3334 ± 0.0046 | 1.1224 ± 0.0098 | 0.2071 ± 0.0146 | 1.0000 |
| 935685383141427.pth | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | ojmb_base_v2 | 100 | 401.7 ± 14.7 | 0.1263 ± 0.0173 | 0.1945 ± 0.0336 | 0.8930 ± 0.0134 | 0.0000 ± 0.0000 | 53.8587 ± 0.7693 | 62.0913 ± 0.0891 | 803.7 ± 0.4 | 0.9998 ± 0.0003 | 1.0196 ± 0.0026 | 0.2838 ± 0.0059 | 0.3623 ± 0.0023 | 0.3617 ± 0.0039 | 1.1201 ± 0.0098 | 0.2044 ± 0.0143 | 1.0000 |
| 149005691968570.pth | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | ojmb_feat_v2 | 100 | 400.9 ± 14.5 | 0.1249 ± 0.0185 | 0.1929 ± 0.0341 | 0.8949 ± 0.0144 | 0.0000 ± 0.0000 | 53.4059 ± 1.3504 | 75.0139 ± 4.9274 | 804.5 ± 0.5 | 0.9999 ± 0.0001 | 1.0128 ± 0.0016 | 0.2858 ± 0.0053 | 0.3623 ± 0.0025 | 0.3462 ± 0.0039 | 1.1172 ± 0.0092 | 0.1998 ± 0.0136 | 1.0000 |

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
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 3.3250 | 0.8221 | no | 0.1205 | -0.0418 | 542 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | 0.0104 | 0.9307 | no | 0.1246 | -0.0162 | 507 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 40 | -0.0047 | 0.9711 | no | -0.0853 | 0.0067 | 1081 |
| data/batching/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 5.5250 | 0.3878 | no | 0.2303 | 0.1697 | 149 |
| data/batching/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 0.0168 | 0.3740 | no | 0.2316 | 0.1748 | 148 |
| data/batching/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | -0.0101 | 0.4070 | no | -0.2186 | -0.1630 | 166 |
| data/batching/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 2.2000 | 0.4673 | no | 0.1127 | 0.1429 | 620 |
| data/batching/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | 0.0064 | 0.5104 | no | 0.1088 | 0.1294 | 664 |
| data/batching/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 40 | -0.0054 | 0.4995 | no | -0.1195 | -0.1328 | 551 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | 2.7600 | 0.3321 | no | 0.0911 | 0.1177 | 948 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | 0.0087 | 0.3292 | no | 0.0985 | 0.1184 | 810 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | 100 | -0.0051 | 0.3579 | no | -0.0877 | -0.1116 | 1022 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 3.6000 | 0.2186 | no | 0.1456 | 0.1469 | 372 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.0104 | 0.1993 | no | 0.1424 | 0.1533 | 389 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | -0.0065 | 0.2372 | no | -0.1279 | -0.1412 | 481 |
| data/batching100/instances | makespan | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 4.3700 | 0.2251 | no | 0.1749 | 0.1456 | 258 |
| data/batching100/instances | relative_error_lb | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0120 | 0.2043 | no | 0.1661 | 0.1524 | 286 |
| data/batching100/instances | scheduling_score | d1.4_d2.4_d3.4_batching_gat_L2_ojmb_node_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0084 | 0.1693 | no | -0.1727 | -0.1650 | 265 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.8400 | 0.4993 | no | 0.0287 | -0.0798 | 9542 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | 0.0016 | 0.4749 | no | 0.0184 | -0.0844 | 23115 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | 100 | -0.0014 | 0.5626 | no | -0.0232 | 0.0684 | 14611 |
| data/batching100/instances | makespan | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 1.6100 | 0.4502 | no | 0.0618 | 0.0921 | 2056 |
| data/batching100/instances | relative_error_lb | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0032 | 0.4983 | no | 0.0406 | 0.0826 | 4757 |
| data/batching100/instances | scheduling_score | d1.2_d2.2_d3.2_batching_gat_L2_ojmb_edge_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0033 | 0.5009 | no | -0.0621 | -0.0821 | 2037 |
| data/batching100/instances | makespan | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.7700 | 0.7445 | no | 0.0354 | 0.0402 | 6280 |
| data/batching100/instances | relative_error_lb | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | 0.0016 | 0.7638 | no | 0.0233 | 0.0371 | 14433 |
| data/batching100/instances | scheduling_score | d1.1_d2.1_d3.1_batching_gat_L2_ojmb_base_v2_s42_steps | d1.3_d2.3_d3.3_batching_gat_L2_ojmb_feat_v2_s42_steps | 100 | -0.0019 | 0.7285 | no | -0.0392 | -0.0428 | 5100 |
