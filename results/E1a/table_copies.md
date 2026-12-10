**Original vs downscaled copies (exact truth, test_pairs.correct_matches, tol 2 px)**

| variant | detector | pair | kp_original | kp_copy | matches | correct | precision |
|---|---|---|---|---|---|---|---|
| natural | harris | frame 1 vs 1.5x down | 509 | 385 | 108 | 44 | 0.407 |
| natural | harris | frame 1 vs 2.0x down | 509 | 323 | 47 | 11 | 0.234 |
| natural | harris | frame 1 vs 3.0x down | 509 | 211 | 37 | 1 | 0.027 |
| natural | sift | frame 1 vs 1.5x down | 1881 | 1073 | 292 | 30 | 0.103 |
| natural | sift | frame 1 vs 2.0x down | 1881 | 616 | 666 | 445 | 0.668 |
| natural | sift | frame 1 vs 3.0x down | 1881 | 308 | 257 | 20 | 0.0778 |
| top509 | harris | frame 1 vs 1.5x down | 509 | 385 | 108 | 44 | 0.407 |
| top509 | harris | frame 1 vs 2.0x down | 509 | 323 | 47 | 11 | 0.234 |
| top509 | harris | frame 1 vs 3.0x down | 509 | 211 | 37 | 1 | 0.027 |
| top509 | sift | frame 1 vs 1.5x down | 509 | 509 | 93 | 7 | 0.0753 |
| top509 | sift | frame 1 vs 2.0x down | 509 | 509 | 215 | 150 | 0.698 |
| top509 | sift | frame 1 vs 3.0x down | 509 | 308 | 81 | 4 | 0.0494 |
