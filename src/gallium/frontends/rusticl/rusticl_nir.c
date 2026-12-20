/*
 * Copyright 2022 Red Hat.
 *
 * SPDX-License-Identifier: MIT
 */

#include "CL/cl.h"

#include "nir.h"
#include "nir_builder.h"

#include "rusticl_nir.h"

static bool
rusticl_lower_intrinsics_filter(const nir_instr* instr, const void* state)
{
    return instr->type == nir_instr_type_intrinsic;
}

static nir_def*
rusticl_lower_intrinsics_instr(
    nir_builder *b,
    nir_instr *instr,
    void* _state
) {
    nir_intrinsic_instr *intrins = nir_instr_as_intrinsic(instr);
    struct rusticl_lower_state *state = _state;

    switch (intrins->intrinsic) {
    case nir_intrinsic_image_deref_format:
    case nir_intrinsic_image_deref_order: {
        int32_t offset;
        nir_deref_instr *deref;
        nir_def *val;
        nir_variable *var;

        if (intrins->intrinsic == nir_intrinsic_image_deref_format) {
            offset = CL_SNORM_INT8;
            var = nir_find_variable_with_location(b->shader, nir_var_uniform, state->format_arr_loc);
        } else {
            offset = CL_R;
            var = nir_find_variable_with_location(b->shader, nir_var_uniform, state->order_arr_loc);
        }

        val = intrins->src[0].ssa;

        if (nir_def_is_deref(val)) {
            nir_deref_instr *deref = nir_def_as_deref(val);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            assert(var);
            val = nir_imm_intN_t(b, var->data.binding, val->bit_size);
        }

        // we put write images after read images
        if (glsl_type_is_image(var->type)) {
            val = nir_iadd_imm(b, val, b->shader->info.num_textures);
        }

        deref = nir_build_deref_var(b, var);
        deref = nir_build_deref_array(b, deref, val);
        val = nir_u2uN(b, nir_load_deref(b, deref), 32);

        // we have to fix up the value base
        val = nir_iadd_imm(b, val, -offset);

        return val;
    }
    case nir_intrinsic_load_global_invocation_id:
        if (intrins->def.bit_size == 64)
            return nir_u2u64(b, nir_load_global_invocation_id(b, 32));
        return NULL;
    case nir_intrinsic_load_base_global_invocation_id:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->base_global_invoc_id_loc));
    case nir_intrinsic_load_base_workgroup_id:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->base_workgroup_id_loc));
    case nir_intrinsic_load_global_size:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->global_size_loc));
    case nir_intrinsic_load_num_workgroups:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->num_workgroups_loc));
    case nir_intrinsic_load_constant_base_ptr:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->const_buf_loc));
    case nir_intrinsic_load_printf_buffer_address:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->printf_buf_loc));
    case nir_intrinsic_load_work_dim:
        assert(nir_find_variable_with_location(b->shader, nir_var_uniform, state->work_dim_loc));
        return nir_u2uN(b, nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->work_dim_loc)),
                        intrins->def.bit_size);
    default:
        return NULL;
    }
}

bool
rusticl_lower_intrinsics(nir_shader *nir, struct rusticl_lower_state* state)
{
    return nir_shader_lower_instructions(
        nir,
        rusticl_lower_intrinsics_filter,
        rusticl_lower_intrinsics_instr,
        state
    );
}

static nir_def*
rusticl_lower_input_instr(struct nir_builder *b, nir_instr *instr, void *_)
{
   nir_intrinsic_instr *intrins = nir_instr_as_intrinsic(instr);
   if (intrins->intrinsic != nir_intrinsic_load_kernel_input)
      return NULL;

   nir_def *ubo_idx = nir_imm_int(b, 0);
   nir_def *uniform_offset = intrins->src[0].ssa;

   assert(intrins->def.bit_size >= 8);
   nir_def *load_result =
      nir_load_ubo(b, intrins->num_components, intrins->def.bit_size,
                   ubo_idx, nir_iadd_imm(b, uniform_offset, nir_intrinsic_base(intrins)));

   nir_intrinsic_instr *load = nir_def_as_intrinsic(load_result);

   nir_intrinsic_set_align_mul(load, nir_intrinsic_align_mul(intrins));
   nir_intrinsic_set_align_offset(load, nir_intrinsic_align_offset(intrins));
   nir_intrinsic_set_range_base(load, nir_intrinsic_base(intrins));
   nir_intrinsic_set_range(load, nir_intrinsic_range(intrins));

   return load_result;
}

bool
rusticl_lower_inputs(nir_shader *shader)
{
   bool progress = false;

   assert(!shader->info.first_ubo_is_default_ubo);

   progress = nir_shader_lower_instructions(
      shader,
      rusticl_lower_intrinsics_filter,
      rusticl_lower_input_instr,
      NULL
   );

   nir_foreach_variable_with_modes(var, shader, nir_var_mem_ubo) {
      var->data.binding++;
      var->data.driver_location++;
   }
   shader->info.num_ubos++;

   if (shader->num_uniforms > 0) {
      const struct glsl_type *type = glsl_array_type(glsl_uint8_t_type(), shader->num_uniforms, 1);
      nir_variable *ubo = nir_variable_create(shader, nir_var_mem_ubo, type, "kernel_input");
      ubo->data.binding = 0;
      ubo->data.explicit_binding = 1;
   }

   shader->info.first_ubo_is_default_ubo = true;
   return progress;
}

static void
create_libclc_config_func_impl(nir_shader *shader, const char *name, bool value)
{
    nir_function *fma = nir_function_create(shader, name);

    fma->num_params = 1;
    fma->params = ralloc_array(fma, nir_parameter, 1);
    fma->params[0] = (struct nir_parameter) {
        .num_components = 1,
        .bit_size = shader->info.cs.ptr_size,
        .is_return = true,
        .type = glsl_uintN_t_type(shader->info.cs.ptr_size),
    };

    nir_function_impl_create(fma);
    nir_builder b = nir_builder_at(nir_before_impl(fma->impl));
    nir_def *param = nir_load_param(&b, 0);
    nir_deref_instr *deref = nir_build_deref_cast(&b, param, nir_var_function_temp, glsl_bool_type(), 0);
    nir_store_deref(&b, deref, nir_imm_bool(&b, value), 0x1);
}

#define SIGNBIT_SP32 0x80000000
#define EXPBITS_SP32 0x7f800000
#define MANTBITS_SP32 0x007fffff

static bool
create_clc_flush_denormal_if_not_supported(nir_function *func, bool dp32)
{
    assert(func->num_params == 2);

    nir_function_impl_create(func);
    nir_builder b = nir_builder_at(nir_before_impl(func->impl));
    nir_def *out = nir_load_param(&b, 0);
    nir_def *in = nir_load_param(&b, 1);

    /* From libclc sources:
     * _CLC_OVERLOAD _CLC_INLINE float __clc_flush_denormal_if_not_supported(float x) {
     *     int ix = __clc_as_int(x);
     *     if (!__clc_fp32_subnormals_supported() && ((ix & EXPBITS_SP32) == 0) && ((ix & MANTBITS_SP32) != 0)) {
     *         ix &= SIGNBIT_SP32;
     *         x = __clc_as_float(ix);
     *     }
     *     return x;
     * }
     */

    nir_def *is_denorm = nir_iand(&b,
        nir_ieq_imm(&b, nir_iand_imm(&b, in, EXPBITS_SP32), 0),
        nir_ine_imm(&b, nir_iand_imm(&b, in, MANTBITS_SP32), 0));
    nir_def *is_denorm_supported = nir_inot(&b, nir_imm_bool(&b, dp32));

    nir_def *flushed;
    nir_if *nif = nir_push_if(&b, nir_iand(&b, is_denorm_supported, is_denorm));
    {
        /* fcanonicalize sadly does not work reliably, maybe a driver bug? */
        flushed = nir_iand_imm(&b, in, SIGNBIT_SP32);
    }
    nir_pop_if(&b, nif);

    nir_def *res = nir_if_phi(&b, flushed, in);

    nir_deref_instr *deref = nir_build_deref_cast(&b, out, nir_var_function_temp, glsl_float_type(), 0);
    nir_store_deref(&b, deref, res, 0x1);

    return nir_progress(true, func->impl, nir_metadata_none);
}

bool
rusticl_insert_libclc_config(nir_shader *shader)
{
    nir_foreach_function_impl(impl, shader)
        nir_no_progress(impl);

    bool has_fma = nir_has_ffma(shader, 32);
    bool daz16 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 16);
    bool daz32 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 32);
    bool daz64 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 64);
    bool dp16 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 16);
    bool dp32 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 32);
    bool dp64 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 64);

    create_libclc_config_func_impl(shader, "__clc_runtime_has_hw_fma32", has_fma);

    create_libclc_config_func_impl(shader, "__clc_fp16_subnormals_supported", dp16);
    create_libclc_config_func_impl(shader, "__clc_fp32_subnormals_supported", dp32);
    create_libclc_config_func_impl(shader, "__clc_fp64_subnormals_supported", dp64);

    /* LLVM-23 renamed the denorm ones and reversed their meaning */
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp16", daz16);
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp32", daz32);
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp64", daz64);

    return true;
}

bool rusticl_fix_libclc(nir_shader *shader)
{
    bool dp32 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 32);

    bool progress = false;
    nir_foreach_function(func, shader) {
        if (func->impl) {
            nir_no_progress(func->impl);
            continue;
        }

        if (strcmp(func->name, "_Z37__clc_flush_denormal_if_not_supportedf") == 0)
            progress |= create_clc_flush_denormal_if_not_supported(func, dp32);
    }

    return progress;
}

#ifdef HAVE_RUSTICL_FLOAT64_SPV
#include "spirv/spirv_info.h"
#include "spirv/nir_spirv.h"
#include "rusticl_float64_spv.h"
#endif

static bool
rusticl_def_is_64bit(nir_def *def, void *state)
{
    bool *lower = state;
    if (def && def->bit_size == 64) {
        *lower = true;
        return false;
    }
    return true;
}

static bool
rusticl_src_is_64bit(nir_src *src, void *state)
{
    bool *lower = state;
    if (src && nir_src_bit_size(*src) == 64) {
        *lower = true;
        return false;
    }
    return true;
}

static bool
rusticl_filter_64_bit_instr(const nir_instr *instr, UNUSED const void *data)
{
    bool lower = false;
    nir_foreach_def((nir_instr *)instr, rusticl_def_is_64bit, &lower);
    if (lower)
        return true;
    nir_foreach_src((nir_instr *)instr, rusticl_src_is_64bit, &lower);
    return lower;
}

static bool
rusticl_filter_double_subgroup(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
    switch (intr->intrinsic) {
    case nir_intrinsic_vote_feq:
        return intr->src[0].ssa->bit_size == 64;
    case nir_intrinsic_reduce:
    case nir_intrinsic_exclusive_scan:
    case nir_intrinsic_inclusive_scan: {
        if (intr->src[0].ssa->bit_size != 64)
            return false;
        unsigned op = nir_intrinsic_reduction_op(intr);
        return nir_op_infos[op].output_type == nir_type_float;
    }
    default:
        return false;
    }
}

nir_shader *
rusticl_create_softfp64(const nir_shader_compiler_options *nir_options, uint32_t address_bits)
{
#ifdef HAVE_RUSTICL_FLOAT64_SPV
    const struct spirv_capabilities spirv_caps = {
        .Addresses = true,
        .Float64 = true,
        .Int8 = true,
        .Int16 = true,
        .Int64 = true,
        .Shader = true,
    };
    struct spirv_to_nir_options spirv_options = {
        .capabilities = &spirv_caps,
        .environment = NIR_SPIRV_VULKAN,
        .create_library = true,
    };

    nir_shader *nir = spirv_to_nir(
        rusticl_float64_spv_source, ARRAY_SIZE(rusticl_float64_spv_source),
        NULL, MESA_SHADER_COMPUTE, "main", &spirv_options, nir_options);
    if (!nir)
        return NULL;

    NIR_PASS(_, nir, nir_lower_system_values);
    NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
    NIR_PASS(_, nir, nir_lower_returns);
    NIR_PASS(_, nir, nir_inline_functions);
    nir_remove_non_exported(nir);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_deref);

    nir_lower_constant_to_temp(nir);
    NIR_PASS(_, nir, nir_lower_variable_initializers, (nir_variable_mode)~0);
    NIR_PASS(_, nir, nir_opt_find_array_copies);
    NIR_PASS(_, nir, nir_opt_copy_prop_vars);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_lower_var_copies);
    NIR_PASS(_, nir, nir_opt_copy_prop_vars);
    NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_opt_cse);
    NIR_PASS(_, nir, nir_opt_gcm, true);

    nir_opt_peephole_select_options peephole_opts = { .limit = 1 };
    NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_opts);
    NIR_PASS(_, nir, nir_opt_dce);

    if (address_bits == 64) {
        nir->info.stage = MESA_SHADER_KERNEL;
        nir->info.cs.ptr_size = 64;
        nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic == nir_intrinsic_load_param) {
                            unsigned idx = nir_intrinsic_param_idx(intr);
                            intr->def.bit_size = 64;
                            if (idx < impl->function->num_params)
                                impl->function->params[idx].bit_size = 64;
                        }
                    } else if (instr->type == nir_instr_type_deref) {
                        nir_deref_instr *deref = nir_instr_as_deref(instr);
                        deref->def.bit_size = 64;
                    }
                }
            }
        }
    }

    nir_sweep(nir);

    return nir;
#else
    (void)nir_options;
    (void)address_bits;
    return NULL;
#endif
}

bool
rusticl_uses_float64(nir_shader *nir)
{
    nir_foreach_function_impl(impl, nir)
        nir_no_progress(impl);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return (nir->info.bit_sizes_float & 64) != 0;
}

bool
rusticl_lower_doubles(nir_shader *nir, const nir_shader *softfp64)
{
    nir_lower_doubles_options opts = nir->options->lower_doubles_options;
    if (!opts)
        return false;

    if ((opts & nir_lower_fp64_full_software) && !softfp64)
        return false;

    bool progress = false;
    bool scalarize = !nir->options->lower_to_scalar;

    if (opts & nir_lower_fp64_full_software) {
        nir_lower_subgroups_options subgroup_opts = {
            .filter = rusticl_filter_double_subgroup,
            .subgroup_size = 0,
            .ballot_bit_size = 32,
            .ballot_components = 4,
            .lower_vote_feq = true,
            .lower_reduce = true,
        };
        bool sub_prog = false;
        NIR_PASS(sub_prog, nir, nir_lower_subgroups, &subgroup_opts);
        progress |= sub_prog;
        scalarize = true;
    }

    if (scalarize) {
        NIR_PASS(progress, nir, nir_lower_alu_to_scalar, rusticl_filter_64_bit_instr, NULL);
        NIR_PASS(progress, nir, nir_lower_phis_to_scalar, NULL, NULL);
    }

    NIR_PASS(progress, nir, nir_lower_frexp);

    bool doubles_prog = false;
    NIR_PASS(doubles_prog, nir, nir_lower_doubles, softfp64, opts);
    progress |= doubles_prog;

    if (doubles_prog) {
        NIR_PASS(_, nir, nir_lower_var_copies);
        NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
        NIR_PASS(_, nir, nir_opt_deref);
        NIR_PASS(_, nir, nir_lower_vars_to_ssa);
        NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
    }

    return progress;
}
