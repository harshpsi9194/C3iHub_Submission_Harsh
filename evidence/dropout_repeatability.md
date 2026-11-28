# Dropout repeatability on the validation set

All four runs used the same checkpoint, fixed tokenizer, and RoPE base of 500.

| Dropout | Source log | Loss | Fact | Rule | Verb agreement |
|---|---|---:|---:|---:|---:|
| Active | `tokenizer_fix_v1_after.txt` | 0.1546 | 66.2% (1530/2311) | 10.2% (173/1696) | 21.0% (589/2805) |
| Active | `dropout_v1_before.txt` | 0.1597 | 64.5% (1491/2311) | 9.4% (160/1696) | 22.9% (643/2805) |
| Disabled | `dropout_v1_after.txt` | 0.1604 | 68.7% (1587/2311) | 15.2% (257/1696) | 23.3% (654/2805) |
| Disabled | `dropout_v1_after_repeating_to_check.txt` | 0.1604 | 68.7% (1587/2311) | 15.2% (257/1696) | 23.3% (654/2805) |
