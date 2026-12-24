# Mesa-Chromaos (ChromaVK)

**Mesa-Chromaos** is Project ChromaOS's standalone Mesa `27.0.0-devel` graphics fork housing **ChromaVK** (`chromavk` / `libvulkan_chromavk.so`), a Vulkan 1.4 (`1.4.370`) and RustiCL OpenCL 3.1 graphics stack tuned for Qualcomm Adreno / Snapdragon silicon (verified on Xiaomi Pad 8 Pro / Adreno 830).

## Highlights

- **Driver Name**: `chromavk` (`libvulkan_chromavk.so`, ICD `chromavk_icd.aarch64.json`)
- **Upstream Base**: Mesa `27.0.0-devel` (commit `2cb8e8d37358242a068e7449ced9058890141538`)
- **Adreno 830 Vulkan Capabilities**:
  - Vulkan API `1.4.370` (`ChromaVK Adreno (TM) 830`)
  - `271` device extensions (`270` on kernels without `MSM_PARAM_USERPTR` for `VK_EXT_external_memory_host`) with hardware / NIR / runtime implementations, including:
    - `VK_EXT_fragment_shader_interlock` (`fragmentShaderPixelInterlock`, `fragmentShaderSampleInterlock`), `shaderSharedInt64Atomics`, `sparseResidencyImage3D` (`sparseResidencyStandard3DBlockShape = false` on Adreno `TILE6_3` `cpp=1/2/4`), and `fullyCoveredFragmentShaderInputVariable` (`SPV_EXT_fragment_fully_covered`)
    - `VK_EXT_shader_long_vector` (`SPV_EXT_long_vector`, `maxVectorComponents = 1024`), `VK_EXT_shader_subgroup_partitioned`, `VK_NV_shader_subgroup_partitioned` (`VK_SUBGROUP_FEATURE_PARTITIONED_BIT_EXT`), `VK_NV_raw_access_chains` (`SPV_NV_raw_access_chains`)
    - `VK_EXT_device_generated_commands` (compute dispatch, graphics draw/drawCount/VB/IB/PC/IES, conditional rendering, and native A830 Mesh/Task DGC)
    - `VK_EXT_mesh_shader` (native Adreno 830 AQE Task/Mesh pipeline, `perprimitiveEXT`, custom/auto `gl_PrimitiveID`, `gl_Layer`/`gl_ViewportIndex`/`gl_CullPrimitiveEXT`, derivatives, FSR, multiview, indirect draw, queries, and GPL)
    - `VK_KHR_fragment_shader_barycentric`, `VK_KHR_opacity_micromap`, `VK_EXT_ray_tracing_invocation_reorder`, `VK_NV_ray_tracing_invocation_reorder`
    - `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_tracing_position_fetch`, `VK_KHR_ray_query`, `VK_EXT_pipeline_library_group_handles`
    - `VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16`, `VK_EXT_descriptor_heap`, `VK_EXT_shader_float8`
    - `VK_KHR_device_address_commands`, `VK_KHR_copy_memory_indirect`, `VK_KHR_maintenance10`
    - `VK_EXT_blend_operation_advanced`, `VK_EXT_shader_tile_image` (with A8XX CCU-to-GMEM draw-to-draw coherency)
    - `VK_EXT_depth_range_unrestricted` (A8XX viewport Z-clamp override)
    - `VK_KHR_device_fault`, `VK_KHR_shader_abort`, `VK_EXT_vertex_address_binding_unrestricted`
    - `VK_EXT_external_memory_host`, `VK_EXT_post_depth_coverage`, `VK_KHR_robustness2`
- **OpenCL (RustiCL)**:
  - OpenCL 3.1 via Gallium Freedreno / RustiCL with software `cl_khr_fp64` support enabled by default on soft-fp64 drivers

## Building

ChromaVK keeps Mesa's `freedreno` driver target (`-Dvulkan-drivers=freedreno`), which builds `libvulkan_chromavk.so` and `chromavk_icd.<arch>.json`:

```bash
meson setup build \
  -Dvulkan-drivers=freedreno \
  -Dgallium-drivers=freedreno \
  -Dgallium-rusticl=true \
  -Dgallium-rusticl-enable-drivers=freedreno
ninja -C build
```

For ChromaOS RPM packaging (`chromaos-mesa.spec` and `0001-chromavk-27.0.patch`), see [`Project-ChromaOS/OS`](https://github.com/Project-ChromaOS/OS).

## License

`Mesa-Chromaos` and Project ChromaOS's ChromaVK contributions (such as `src/freedreno/vulkan/tu_dgc.cc`, `src/freedreno/vulkan/tu_nir_lower_barycentric.cc`, `src/freedreno/vulkan/tu_nir_lower_cooperative_matrix.cc`, `src/freedreno/vulkan/tu_nir_lower_mesh.cc`, `src/freedreno/vulkan/tu_pipeline_rt.cc`, and the combined repository distribution) are licensed under the **GNU General Public License v3.0 (GPLv3)** — see [`LICENSE`](LICENSE).

Upstream Mesa 3D files included in this repository retain their original copyrights and permissive licenses (MIT, BSD-3-Clause, Apache-2.0, SGI-B-2.0, and others; see [`licenses/`](licenses/) and individual file headers).
