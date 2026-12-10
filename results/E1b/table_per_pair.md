**Baseline vs final, per test pair**

| version | pair | kp_a | kp_b | matches | correct | precision |
|---|---|---|---|---|---|---|
| baseline | down1.5x | 1881 | 1073 | 292 | 30 | 0.103 |
| baseline | down2.0x | 1881 | 616 | 666 | 445 | 0.668 |
| baseline | down3.0x | 1881 | 308 | 257 | 20 | 0.0778 |
| baseline | rot15 | 1881 | 2825 | 208 | 72 | 0.346 |
| baseline | rot30 | 1881 | 3503 | 816 | 653 | 0.8 |
| baseline | rot90 | 1881 | 1107 | 1113 | 1032 | 0.927 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down1.5x | 6900 | 3626 | 2224 | 1649 | 0.741 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down2.0x | 6900 | 2207 | 1965 | 1367 | 0.696 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | down3.0x | 6900 | 1255 | 1412 | 747 | 0.529 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot15 | 6900 | 9002 | 1989 | 1634 | 0.822 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot30 | 6900 | 11310 | 2472 | 2116 | 0.856 |
| scale_window+orient_interp+trilinear+clip+upsample+multi_orient | rot90 | 6900 | 4041 | 4080 | 3804 | 0.932 |
