# M4: top operators by self CPU time (batch size 8, 5 runs after warm-up)

## ResNet-18, eager

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::mkldnn_convolution` | 100 | 385.3 | 78.7 % |
| `aten::max_pool2d_with_indices` | 5 | 62.9 | 12.9 % |
| `aten::native_batch_norm` | 100 | 20.0 | 4.1 % |
| `aten::empty` | 800 | 5.7 | 1.2 % |
| `aten::clamp_min_` | 85 | 5.4 | 1.1 % |
| `aten::add_` | 40 | 4.2 | 0.9 % |
| `aten::_convolution` | 100 | 0.8 | 0.2 % |
| `aten::_batch_norm_impl_index` | 100 | 0.8 | 0.2 % |
| `aten::addmm` | 5 | 0.7 | 0.1 % |
| `aten::as_strided_` | 100 | 0.6 | 0.1 % |

## ResNet-18, compiled + freezing

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::mkldnn_convolution` | 100 | 331.2 | 86.2 % |
| `## Call CompiledFxGraph fm7fonnpi6mv2guf6hgiz3icdqyxckwgta4xlpl2u7omw77k6eza ##` | 5 | 46.7 | 12.1 % |
| `aten::_convolution` | 100 | 1.8 | 0.5 % |
| `TorchDynamo Cache Lookup` | 5 | 1.4 | 0.4 % |
| `Torch-Compiled Region: 0/4` | 5 | 0.8 | 0.2 % |
| `aten::addmm` | 5 | 0.6 | 0.2 % |
| `aten::convolution` | 100 | 0.5 | 0.1 % |
| `aten::resize_` | 100 | 0.4 | 0.1 % |
| `aten::empty` | 100 | 0.4 | 0.1 % |
| `Pregraph bytecode` | 5 | 0.1 | 0.0 % |

## DistilBERT, eager

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::addmm` | 190 | 1099.0 | 86.8 % |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | 30 | 73.7 | 5.8 % |
| `aten::copy_` | 195 | 31.0 | 2.4 % |
| `aten::gelu` | 30 | 22.2 | 1.8 % |
| `aten::native_layer_norm` | 65 | 11.1 | 0.9 % |
| `aten::add` | 65 | 11.0 | 0.9 % |
| `aten::linear` | 190 | 3.5 | 0.3 % |
| `aten::empty` | 295 | 2.4 | 0.2 % |
| `aten::as_strided` | 715 | 1.7 | 0.1 % |
| `aten::t` | 190 | 1.4 | 0.1 % |

## DistilBERT, compiled + freezing

| Operator | Calls (5 runs) | Self CPU ms (5 runs) | Share of self CPU time |
|---|---:|---:|---:|
| `aten::addmm` | 190 | 1124.7 | 85.2 % |
| `## Call CompiledFxGraph fe5bf7yl5ombcvfgfqqh5ywryfoqxefiy2xf6x7wiajpdloeintn ##` | 5 | 77.4 | 5.9 % |
| `aten::_scaled_dot_product_flash_attention_for_cpu` | 30 | 77.4 | 5.9 % |
| `aten::copy_` | 190 | 29.6 | 2.2 % |
| `TorchDynamo Cache Lookup` | 5 | 3.2 | 0.2 % |
| `aten::as_strided` | 400 | 3.1 | 0.2 % |
| `Torch-Compiled Region: 1/3` | 5 | 1.0 | 0.1 % |
| `aten::expand` | 220 | 0.9 | 0.1 % |
| `aten::transpose` | 180 | 0.8 | 0.1 % |
| `aten::empty` | 90 | 0.4 | 0.0 % |

Machine: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 logical CPUs; torch 2.15.0+cpu; threads=4; warm-up=10, timed iterations=50 x 3 interleaved repeats. Speedup = eager median / variant median; "(noise)" = inside the run-to-run spread.
