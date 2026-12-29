# Copyright (C) 2026 Project ChromaOS Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

prism_shaders = [
  ['prism_luma.comp',           'prism_luma'],
  ['prism_luma_ds.comp',        'prism_luma_ds'],
  ['prism_flow.comp',           'prism_flow'],
  ['prism_flow_smooth.comp',    'prism_flow_smooth'],
  ['prism_scd.comp',            'prism_scd'],
  ['prism_fg_dilate.comp',      'prism_fg_dilate'],
  ['prism_nn_in.comp',          'prism_nn_in'],
  ['prism_nn_in_temporal.comp', 'prism_nn_in_temporal'],
  ['prism_conv.comp',           'prism_conv'],
  ['prism_tsr_sr.comp',         'prism_tsr_sr'],
  ['prism_fg_warp.comp',        'prism_fg_warp'],
  ['prism_fg_inpaint_pyr.comp', 'prism_fg_inpaint_pyr'],
  ['prism_fg_inpaint.comp',     'prism_fg_inpaint'],
  ['prism_fg_ui.comp',          'prism_fg_ui'],
  ['prism_fg_flow_in.comp',     'prism_fg_flow_in'],
  ['prism_fg_synth_in.comp',    'prism_fg_synth_in'],
  ['prism_fg_neural_comp.comp', 'prism_fg_neural_comp'],
]

tu_prism_include_dir = dir_source_root + '/src/freedreno/vulkan/prism'
tu_prism_includes = files('prism_defines.h')

prism_spv = []
foreach s : prism_shaders
  prism_spv += custom_target(
    s[1] + '.spv.h',
    input : s[0],
    output : s[1] + '.spv.h',
    command : [
      prog_glslang, '-V', '-I' + tu_prism_include_dir,
      '--target-env', 'spirv1.5', '-x', '-o', '@OUTPUT@', '@INPUT@',
      glslang_quiet,
    ],
    depend_files : [tu_prism_includes],
  )
endforeach
