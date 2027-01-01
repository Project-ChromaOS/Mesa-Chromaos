# Copyright (C) 2026 Project-ChromaOS
# SPDX-License-Identifier: GPL-3.0-or-later
#
# ADVK: Clean-slate modern Vulkan 1.4 driver for Adreno A7xx / A8xx GPUs,
# powered natively by the Rust IR-Next shader compiler backend.
# Zero legacy Turnip (tu_*) code, zero A3xx-A6xx support, zero libfreedreno_ir3!

advk_entrypoints = custom_target(
  'advk_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['advk_entrypoints.h', 'advk_entrypoints.cc'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'advk',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

advk_files = files(
  'advk_a2d.cc',
  'advk_cmd_buffer.cc',
  'advk_cs.cc',
  'advk_cs.h',
  'advk_descriptor.cc',
  'advk_device.cc',
  'advk_graphics.cc',
  'advk_image.cc',
  'advk_instance.cc',
  'advk_physical_device.cc',
  'advk_private.h',
  'advk_shader.cc',
)

advk_deps = []
advk_flags = []
advk_includes = [
  inc_include,
  inc_src,
  inc_freedreno,
]
advk_wsi = false

if freedreno_kmds.contains('kgsl')
  advk_files += files('advk_knl_kgsl.cc')
  advk_flags += '-DADVK_USE_KGSL'
  advk_includes += include_directories('../vulkan')
else
  advk_files += files('advk_knl_msm.cc')
  advk_deps += dep_libdrm
endif

if with_platform_x11
  advk_deps += dep_xcb_dri3
  advk_wsi = true
endif

if with_platform_wayland
  advk_deps += dep_wayland_client
  advk_wsi = true
endif

if system_has_kms_drm and not with_platform_android
  advk_wsi = true
endif

if with_platform_android
  advk_deps += dep_android
endif

if advk_wsi
  advk_files += files('advk_wsi.cc')
  advk_flags += '-DADVK_USE_WSI_PLATFORM'
endif

advk_cpp_args = cpp.get_supported_arguments([
  '-fno-exceptions',
  '-fno-rtti',
  '-Wno-c99-designator',
  '-Wno-missing-braces',
  '-Wno-narrowing',
  '-Wno-pointer-arith',
  '-Wno-reorder-init-list',
  '-Wno-sign-compare',
  '-Wno-switch',
  '-Wno-unused-function',
  '-Wno-write-strings',
])

libvulkan_advk = shared_library(
  'vulkan_advk',
  [advk_files, advk_entrypoints, freedreno_xml_header_files, sha1_h, u_format_pack_h],
  include_directories : advk_includes,
  link_with : [
    libfreedreno_layout,
  ],
  dependencies : [
    idep_freedreno_ir_next,
    idep_libfreedreno_common,
    dep_dl,
    dep_m,
    dep_thread,
    idep_nir,
    advk_deps,
    idep_vulkan_util,
    idep_vulkan_runtime,
    idep_vulkan_wsi,
    idep_mesautil,
  ],
  c_args : [no_override_init_args, advk_flags],
  cpp_args : [advk_cpp_args, advk_flags],
  gnu_symbol_visibility : 'hidden',
  link_args : [vulkan_icd_link_args, ld_args_bsymbolic, ld_args_gc_sections, ld_args_build_id],
  link_depends : vulkan_icd_link_depends,
  install : true,
)

advk_icd_name = libname_prefix + 'vulkan_advk.' + libname_suffix

advk_icd = custom_target(
  'advk_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'advk_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', advk_icd_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

advk_devenv_icd = custom_target(
  'advk_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'advk_devenv_icd.@0@.json'.format(host_machine.cpu()),
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', advk_icd_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', advk_devenv_icd.full_path())
