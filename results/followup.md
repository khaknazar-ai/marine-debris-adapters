### Follow-up models: Marine Debris IoU

| Model | Official test | Central America | Hispaniola | Other places | Mean of three regions | minus full fine-tuning | minus attention model | Macro-F1, three regions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full fine-tuning (from the first round) | 0.494 | 0.542 | 0.728 | 0.495 | 0.588 |  | -0.061 (-0.103 to -0.022) | 0.788 |
| LoRA, all 12 blocks, rank 16 | 0.419 | 0.424 | 0.733 | 0.395 | 0.517 | -0.071 (-0.108 to -0.029) | -0.132 (-0.174 to -0.085) | 0.779 |
| + indices, plain mixing layer | 0.623 | 0.600 | 0.713 | 0.505 | 0.606 | +0.018 (-0.041 to +0.078) | -0.043 (-0.095 to +0.004) | 0.785 |
| **+ indices, attention over sources** | 0.671 | 0.614 | 0.785 | 0.548 | 0.649 | +0.061 (+0.022 to +0.103) |  | 0.787 |
| Learned map of where not to look, in attention | 0.436 | 0.594 | 0.742 | 0.504 | 0.613 | +0.025 (-0.011 to +0.069) | -0.036 (-0.080 to +0.013) | 0.785 |
| The same map, in attention and output | 0.437 | 0.508 | 0.695 | 0.486 | 0.563 | -0.025 (-0.075 to +0.019) | -0.086 (-0.140 to -0.032) | 0.771 |
| Control: the map is learned but not used | 0.451 | 0.553 | 0.751 | 0.526 | 0.610 | +0.022 (-0.017 to +0.061) | -0.039 (-0.091 to +0.011) | 0.797 |
| Attention model, 32 x 32 window | 0.652 | 0.630 | 0.760 | 0.547 | 0.645 | +0.057 (-0.003 to +0.134) | -0.004 (-0.056 to +0.067) | 0.780 |
| Attention model + Lovasz loss | 0.746 | 0.574 | 0.832 | 0.651 | 0.686 | +0.098 (+0.037 to +0.164) | +0.037 (-0.014 to +0.093) | 0.791 |
| Attention model, 32 x 32 window + Lovasz loss | 0.782 | 0.595 | 0.785 | 0.623 | 0.668 | +0.080 (+0.007 to +0.161) | +0.019 (-0.052 to +0.098) | 0.804 |
| Attention model + 111 MADOS scenes in training | 0.553 | 0.603 | 0.813 | 0.483 | 0.633 | +0.045 (-0.008 to +0.109) | -0.016 (-0.066 to +0.046) | 0.816 |
| Attention model + an expert per water type | 0.658 | 0.670 | 0.788 | 0.478 | 0.645 | +0.057 (+0.018 to +0.106) | -0.004 (-0.034 to +0.031) | 0.778 |
| Control: the same experts, always weighted equally | 0.667 | 0.587 | 0.753 | 0.527 | 0.622 | +0.034 (-0.011 to +0.079) | -0.027 (-0.061 to +0.001) | 0.788 |

Official test, attention model minus full fine-tuning: +0.177 (+0.101 to +0.257)
