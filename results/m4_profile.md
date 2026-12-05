# M4: top operators by self CPU time (batch size 8, 5 runs after warm-up)

## ResNet-18, eager

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::mkldnn_convolution` | 100 | 368.4 | 78.6 % |
| `aten::max_pool2d_with_indices` | 5 | 65.3 | 13.9 % |
| `aten::native_batch_norm` | 100 | 14.8 | 3.2 % |
| `aten::clamp_min_` | 85 | 7.1 | 1.5 % |
| `aten::empty` | 800 | 4.3 | 0.9 % |
| `aten::add_` | 40 | 3.8 | 0.8 % |
| `aten::_convolution` | 100 | 0.8 | 0.2 % |
| `aten::_batch_norm_impl_index` | 100 | 0.8 | 0.2 % |
| `aten::addmm` | 5 | 0.7 | 0.1 % |
| `aten::conv2d` | 100 | 0.5 | 0.1 % |

## ResNet-18, compiled + freezing

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::mkldnn_convolution` | 100 | 343.6 | 86.2 % |
| `## Call CompiledFxGraph f7wsqvsgabi5zbzypgbi6a7oguszi6ik5eroh6xkv7etiqxdnydu ##` | 5 | 47.0 | 11.8 % |
| `Torch-Compiled Region: 0/4` | 5 | 2.6 | 0.6 % |
| `TorchDynamo Cache Lookup` | 5 | 1.6 | 0.4 % |
| `aten::_convolution` | 100 | 1.5 | 0.4 % |
| `aten::addmm` | 5 | 0.6 | 0.2 % |
| `aten::resize_` | 100 | 0.4 | 0.1 % |
| `aten::convolution` | 100 | 0.4 | 0.1 % |
| `aten::empty` | 100 | 0.4 | 0.1 % |
| `Pregraph bytecode` | 5 | 0.2 | 0.0 % |

## DistilBERT, eager

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::addmm` | 190 | 997.4 | 86.9 % |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | 30 | 65.7 | 5.7 % |
| `aten::copy_` | 195 | 28.9 | 2.5 % |
| `aten::gelu` | 30 | 20.8 | 1.8 % |
| `aten::add` | 65 | 10.5 | 0.9 % |
| `aten::native_layer_norm` | 65 | 10.2 | 0.9 % |
| `aten::linear` | 190 | 3.0 | 0.3 % |
| `aten::empty` | 295 | 1.6 | 0.1 % |
| `aten::as_strided` | 715 | 1.4 | 0.1 % |
| `aten::index_select` | 10 | 1.2 | 0.1 % |

## DistilBERT, compiled + freezing

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::addmm` | 190 | 1114.6 | 85.1 % |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | 30 | 77.0 | 5.9 % |
| `## Call CompiledFxGraph f2o7rdtc2adxp7cmjlilkhyv2dlfk45nnfmswt6dshogzyq7aicw ##` | 5 | 57.9 | 4.4 % |
| `aten::copy_` | 190 | 49.8 | 3.8 % |
| `aten::as_strided` | 400 | 3.1 | 0.2 % |
| `TorchDynamo Cache Lookup` | 5 | 3.0 | 0.2 % |
| `Torch-Compiled Region: 1/3` | 5 | 1.1 | 0.1 % |
| `aten::transpose` | 180 | 1.0 | 0.1 % |
| `aten::expand` | 220 | 1.0 | 0.1 % |
| `aten::empty_strided` | 30 | 0.4 | 0.0 % |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = eager median / variant median; "(noise)" = inside the run-to-run spread.
