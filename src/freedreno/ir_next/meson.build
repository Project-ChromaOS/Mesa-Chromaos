# Copyright (C) 2026 Project-ChromaOS
# SPDX-License-Identifier: GPL-3.0-or-later
#
# IR-Next: Modern Rust shader compiler backend for Adreno A7xx / A8xx.

irn_isa_gen_rs = custom_target(
  'isa_gen.rs',
  input : ['irn_isa_gen.py', '../isa/ir3.xml'],
  output : 'isa_gen.rs',
  command : [
    prog_python, '@INPUT0@',
    '--xml', '@INPUT1@',
    '--isaspec-dir', join_paths(dir_source_root, 'src/compiler/isaspec'),
    '--out', '@OUTPUT@',
  ],
  depend_files : [
    '../isa/ir3-common.xml',
    '../isa/ir3-cat0.xml',
    '../isa/ir3-cat1.xml',
    '../isa/ir3-cat2.xml',
    '../isa/ir3-cat3.xml',
    '../isa/ir3-cat4.xml',
    '../isa/ir3-cat5.xml',
    '../isa/ir3-cat6.xml',
    '../isa/ir3-cat7.xml',
    isaspec_py_deps,
  ],
)

_libir_next_c = static_library(
  'ir_next_c',
  files('irn_nir.c', 'irn.h', 'irn_bindings.h'),
  include_directories : [inc_freedreno, inc_include, inc_src],
  c_args : [no_override_init_args, soong_compat_c_args],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_nir_headers, idep_mesautil],
  build_by_default : false,
)

_irn_bindings_rs = rust.bindgen(
  input : ['irn_bindings.h'],
  output : 'irn_bindings.rs',
  include_directories : [inc_freedreno, inc_include, inc_src],
  c_args : [
    pre_args,
    bindgen_c_args,
  ],
  args : [
    bindgen_output_args,
    compiler_rs_bindgen_blocklist,
    '--raw-line', 'use compiler::bindings::*;',
    '--allowlist-type', 'ir3_compiler',
    '--allowlist-type', 'ir3_shader_variant',
    '--allowlist-type', 'ir3_shader_options',
    '--allowlist-type', 'ir3_shader_key',
    '--allowlist-type', 'ir3_const_state',
    '--allowlist-type', 'ir3_const_alloc.*',
    '--allowlist-type', 'ir3_driver_params_.*',
    '--allowlist-type', 'ir3_bary',
    '--allowlist-type', 'ir3_info',
    '--allowlist-type', 'ir3_wavesize_option',
    '--allowlist-type', 'ir3_push_consts_type',
    '--allowlist-type', 'fd_dev_info',
    '--allowlist-var', 'IR3_.*',
    '--allowlist-var', 'IJ_.*',
    '--allowlist-function', 'irn_.*',
    '--blocklist-type', 'glsl_.*',
    '--blocklist-type', 'pipe_format.*',
    '--no-prepend-enum-name',
    '--with-derive-default',
  ],
  dependencies : [
    idep_nir_headers,
    idep_mesautil,
  ],
)

_libir_next_bindings_rs = static_library(
  'ir_next_bindings',
  _irn_bindings_rs,
  gnu_symbol_visibility : 'hidden',
  dependencies : [
    idep_compiler_rs,
    idep_mesa_util_rs,
  ],
  rust_abi : 'rust',
  build_by_default : false,
)

_irn_rust_args = [
  rust_global_args,
  rust_2024_lint_args,
  '-Anon_snake_case',
  '-Aclippy::needless_range_loop',
  '-Aclippy::too_many_arguments',
  '-Clink-arg=-Wno-unused-command-line-argument',
]

_irn_rs_sources = structured_sources([
  'src/lib.rs',
  'src/ir.rs',
  'src/isa.rs',
  'src/from_nir.rs',
  'src/preamble.rs',
  'src/opt.rs',
  'src/ra.rs',
  'src/sched.rs',
  'src/legalize.rs',
  'src/encode.rs',
  irn_isa_gen_rs,
])

_libir_next_rs = static_library(
  'ir_next_rs',
  _irn_rs_sources,
  gnu_symbol_visibility : 'hidden',
  rust_abi : 'c',
  rust_args : _irn_rust_args,
  dependencies : [
    idep_compiler_rs,
    idep_mesa_util_rs,
  ],
  link_with : [
    _libir_next_bindings_rs,
    _libir_next_c,
  ],
  build_by_default : false,
)

idep_freedreno_ir_next = declare_dependency(
  include_directories : include_directories('.'),
  link_with : [_libir_next_rs, _libir_next_c],
)
