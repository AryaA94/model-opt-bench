# M4: what Inductor fused (batch size 8)

Kernel names list the operations fused into one generated C++ loop. Library calls are operations Inductor hands to an existing kernel (oneDNN / MKL) instead of generating code; counts are call sites in the generated code for one forward pass.

## ResNet-18, compiled

5 distinct fused kernel types:

- `cpp_fused__native_batch_norm_legit_no_training_add_convolution_relu`
- `cpp_fused__native_batch_norm_legit_no_training_add_mean_relu`
- `cpp_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu`
- `cpp_fused__native_batch_norm_legit_no_training_convolution_relu`
- `cpp_fused_convolution`

Library calls in the generated code:

- `extern_kernels.convolution` x 20
- `extern_kernels.addmm` x 1

## ResNet-18, compiled + freezing

5 distinct fused kernel types:

- `cpp_fused__native_batch_norm_legit_no_training_add_mean_relu`
- `cpp_fused__native_batch_norm_legit_no_training_add_relu`
- `cpp_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu`
- `cpp_fused__native_batch_norm_legit_no_training_relu`
- `cpp_fused_convolution`

Library calls in the generated code:

- `extern_kernels.convolution` x 20
- `extern_kernels.addmm` x 1

## DistilBERT, compiled

5 distinct fused kernel types:

- `cpp_fused__scaled_dot_product_flash_attention_for_cpu__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where`
- `cpp_fused__unsafe_view_add_native_layer_norm`
- `cpp_fused__unsafe_view_gelu`
- `cpp_fused_add_embedding_native_layer_norm_slice`
- `cpp_fused_relu`

Library calls in the generated code:

- `extern_kernels.addmm` x 38
- `torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default` x 6

## DistilBERT, compiled + freezing

5 distinct fused kernel types:

- `cpp_fused__scaled_dot_product_flash_attention_for_cpu__to_copy__unsafe_view_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_transpose_unsqueeze_view_where`
- `cpp_fused__unsafe_view_add_native_layer_norm`
- `cpp_fused__unsafe_view_gelu`
- `cpp_fused_add_embedding_native_layer_norm_slice`
- `cpp_fused_relu`

Library calls in the generated code:

- `extern_kernels.addmm` x 38
- `torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default` x 6
