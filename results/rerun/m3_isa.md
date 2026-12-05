| Model | oneDNN primitive | Implementation (kernel:ISA) | Calls in one forward pass |
|---|---|---|---:|
| int8 static, compiled | convolution | `brg_conv_fwd:avx10_1_512_amx` | 17 |
| int8 static, compiled | convolution | `brgconv_1x1:avx10_1_512_amx` | 3 |
| int8 static, compiled | matmul | `brg_matmul:avx10_1_512_amx` | 1 |
| fp32 compiled | convolution | `brg_conv_fwd:avx512_core` | 17 |
| fp32 compiled | convolution | `brgconv_1x1:avx512_core` | 3 |

Batch size 8; logged with `ONEDNN_VERBOSE=1`.
