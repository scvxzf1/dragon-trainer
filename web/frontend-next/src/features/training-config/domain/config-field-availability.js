import {
    CHIMERA_UI_DEFAULT_FIELDS,
    FORM_UI_DEFAULTS,
    IP_ADAPTER_UI_DEFAULT_FIELDS,
    LOKR_SCOPED_FIELD_KEYS,
    METHOD_SCOPED_CONFIG_FORM_FIELDS,
    NETWORK_ARG_FIELD_MAP,
    SPD_UI_DEFAULT_FIELDS,
    VERA_SCOPED_FIELD_KEYS,
} from './defaults.js';
import { normalizeBooleanConfigValue } from './config-field-types.js';
import { parseBooleanNetworkArg, networkArgOptions } from './network-args.js';
import {
    composableInt8RequiredValue,
    fp8RequiredValue,
    isComposableInt8BaseCompute,
    isFp8BaseCompute,
    isJetfireBaseCompute,
    modelFamilyCapability,
    modelFamilyFromValues,
    modelFamilyOptionSupported,
    modelFamilyPipelineCapability,
    modelFamilySupportsPipelineParallel,
    normalizeModelFamily,
    pipelineParallelEnabled,
} from './model-family.js';

const CONVROT_FIELD_KEYS = new Set([
    'convrot_group_size',
    'convrot_scope',
    'convrot_hadamard',
    'convrot_min_in_features',
    'convrot_largest_in_features_only',
    'convrot_large_layer_mode',
    'convrot_large_min_in_features',
]);

const JETFIRE_DX_CACHE_KEYS = new Set(['jetfire_dx_transpose_cache', 'jetfire_dx_transpose_cache_max_mib']);
const JETFIRE_BACKWARD_FIELD_KEYS = new Set([
    'jetfire_backward_scale', 'jetfire_stochastic_rounding', ...JETFIRE_DX_CACHE_KEYS,
]);
export const JETFIRE_FIELD_KEYS = new Set([
    'jetfire_mode', 'jetfire_scope', 'jetfire_fused_nonlinear', ...JETFIRE_BACKWARD_FIELD_KEYS,
]);

// The current UI catalog omits QuantizationCapabilitySpec.supports_qtip_runtime.
const QTIP_RUNTIME_FAMILIES = new Set(['krea2_raw', 'z_image', 'qwen_image_2_1', 'moss_image']);
const QTIP_JETFIRE_CHILD_KEYS = new Set([
    'qtip_jetfire_scale', 'qtip_jetfire_backward_scale', 'qtip_jetfire_stochastic_rounding',
    'qtip_jetfire_shared_qkv', 'qtip_jetfire_cache_mib',
]);

const PIPELINE_PARALLEL_FIELD_KEYS = new Set([
    'pipeline_parallel',
    'pipeline_parallel_stages',
    'pipeline_parallel_microbatches',
    'pipeline_parallel_blocks_to_swap',
    'pipeline_parallel_schedule',
    'pipeline_parallel_split',
]);

const MOSS_PP_REQUIRED = {
    timestep_sampling: 'uniform',
    discrete_flow_shift: 1,
    loss_type: 'l2',
    weighting_scheme: 'none',
    masked_loss: false,
    caption_dropout_rate: 0,
    auto_block_swap: false,
    selective_checkpoint: 'off',
    blocks_to_swap: 0,
    torch_compile: false,
};

const COMPILE_CHILD_KEYS = new Set([
    'compile_block_scope',
    'compile_inductor_mode',
    'compile_dynamic_seq',
    'compile_seq_bands',
    'activation_memory_budget',
    'use_custom_down_autograd',
]);

const BLOCK_SWAP_CHILD_KEYS = new Set([
    'block_swap_transfer_dtype',
    'block_swap_restore_mode',
    'block_swap_int8_restore_mode',
    'block_swap_int8_staging_ring',
    'block_swap_int8_dual_stream',
    'block_swap_int8_restore_chunk_rows',
    'block_swap_disk_slab_dir',
    'block_swap_disk_ring_size',
    'block_swap_disk_evict_page_cache',
    'disable_block_swap_for_eval',
    'block_swap_profile_jsonl',
]);

// int8-only knobs: gated on transfer_dtype=int8, then narrowed by restore mode
// (staging_ring/dual_stream belong to fused, chunk_rows to reuse_storage).
const BLOCK_SWAP_INT8_FUSED_KEYS = new Set([
    'block_swap_int8_staging_ring',
    'block_swap_int8_dual_stream',
]);

const BLOCK_SWAP_DISK_SLAB_CHILD_KEYS = new Set([
    'block_swap_disk_ring_size',
    'block_swap_disk_evict_page_cache',
]);

const PROBE_PARENT_BY_KEY = new Map([
    ['memory_probe_max_steps', 'memory_probe_jsonl'],
    ['peak_probe_max_steps', 'peak_probe_jsonl'],
    ['peak_probe_level', 'peak_probe_jsonl'],
    ['gradient_flow_probe_every_n_steps', 'gradient_flow_probe_jsonl'],
    ['gradient_flow_probe_dense_steps', 'gradient_flow_probe_jsonl'],
]);

const CACHE_PARENT_BY_KEY = new Map([
    ['reuse_vae_latents', ['use_vae_cache', 'VAE 缓存', 'vae-cache-disabled']],
    ['reuse_text_encoder_cache', ['use_text_cache', '文本缓存', 'text-cache-disabled']],
]);

const FAMILY_LABELS = Object.freeze({
    lokr: 'LoKr',
    vera: 'VeRA',
    soft_tokens: 'Soft Tokens',
    ip_adapter: 'IP-Adapter',
    easycontrol: 'EasyControl',
});

const METHOD_LABELS = Object.freeze({
    spd: 'SPD',
    chimera: 'ChimeraHydra',
    ip_adapter: 'IP-Adapter',
    easycontrol: 'EasyControl',
    soft_tokens: 'Soft Tokens',
});

const LORA_ADAPTER_KINDS = new Set(['lora', 'loha', 'lokr', 'glora', 'vera']);
const LORA_ADAPTER_METHODS = new Set([
    'lora', 'glora', 'loha', 'lokr', 'ortholora', 'tlora', 'hydralora', 'reft', 'chimera',
]);
const SHARED_METHOD_FIELD_KEYS = new Set(['seed', 'channel_scaling_alpha']);
const FAMILY_CAPABILITY_FIELD_KEYS = new Set([
    'network_module',
    'lora_adapter_kind',
    'attn_mode',
    'qwen_image_2_1_task',
    'selective_checkpoint_blocks',
    'krea2_attn_fp16',
    ...CONVROT_FIELD_KEYS,
]);

function unavailable(reason, code) {
    return { enabled: false, reason, code };
}

function contextValue(context, key, fallback = undefined) {
    if (Object.prototype.hasOwnProperty.call(context?.values || {}, key)) return context.values[key];
    return fallback;
}

function toggleEnabled(context, key, fallback = false) {
    return normalizeBooleanConfigValue(key, contextValue(context, key, fallback), fallback);
}

function matchesRequiredValue(context, key, required) {
    const current = contextValue(context, key, required);
    if (typeof required === 'boolean') return normalizeBooleanConfigValue(key, current, required) === required;
    if (typeof required === 'number') {
        return current == null || current === '' || (typeof current !== 'boolean' && Number(current) === required);
    }
    return String(current).trim().toLowerCase() === required;
}

function choiceEnabled(value) {
    if (value === true || value === 1) return true;
    return !['', '0', 'false', 'none', 'off', 'disabled'].includes(String(value ?? '').trim().toLowerCase());
}

function trainingTaskAvailability(key, context, capability) {
    if (!capability) return null;
    const qwen = capability.name === 'qwen_image_2_1' && key === 'qwen_image_2_1_task';
    // Older Qwen catalogs omitted the selector. Explicit null means no selector.
    const { training_task_key: taskKey = qwen ? key : null } = capability;
    if (!taskKey || taskKey !== key) return null;
    const task = String(contextValue(context, key, 't2i') ?? '').trim().toLowerCase();
    const supported = qwen
        ? modelFamilyOptionSupported(key, capability.name, task)
        : !Array.isArray(capability.supported_tasks) || capability.supported_tasks.includes(task);
    if (supported) return null;
    return {
        enabled: true, code: qwen ? 'qwen-task-unsupported' : 'family-task-unsupported',
        reason: `当前 ${qwen ? 'Qwen' : capability.display_name || capability.name} 任务不受支持，请选择已声明的训练任务。`,
    };
}

function dynamicCompileAvailability(key, context, capability, modelFamily) {
    const supported = capability?.ui_constraints?.[key];
    if (supported === true) return null;
    // Let imported conflicts be corrected even when torch_compile is off.
    if (toggleEnabled(context, key)) return { enabled: true, reason: '', code: null };
    const bands = key === 'compile_seq_bands';
    const feature = bands ? '分带动态序列编译' : '动态序列编译';
    if (capability?.name === 'krea2_raw') {
        return unavailable(`Krea-2 使用固定 token-family 编译图，不支持${feature}。`,
            bands ? 'krea2-compile-seq-bands' : 'krea2-compile-dynamic-seq');
    }
    if (capability?.name === 'moss_image') {
        return unavailable(`MOSS-Image 当前不支持${feature}（${key}=false）。`, 'moss-fixed-contract');
    }
    if (supported !== false) {
        return unavailable(`模型族 ${modelFamily} 未声明 ${key} 能力，请使用 false。`,
            capability ? 'model-family-constraints-missing' : 'model-family-unknown');
    }
    return unavailable(`${capability.display_name || modelFamily} 不支持${feature}。`,
        bands ? 'family-compile-seq-bands-unsupported' : 'family-compile-dynamic-seq-unsupported');
}

function fp8NetworkConflicts(raw) {
    const options = networkArgOptions(raw);
    if (options === undefined) return ['network_args'];
    return ['dora', 'dora_wd', 'use_dora', 'train_base', 'unfreeze_base', 'unfrozen']
        .filter((flag) => parseBooleanNetworkArg(options?.[flag]))
        .map((flag) => `network_args.${flag}`);
}

export function fp8FieldAvailability(key, context) {
    const baseCompute = context.baseCompute || contextValue(context, 'base_compute');
    if (!isFp8BaseCompute(baseCompute)) return null;
    if (key === 'base_compute') {
        const conflicts = ['full_fp16', 'train_base', 'unfreeze_base', 'unfrozen', 'dora', 'use_dora',
            'qwen_fused_projections'].filter((flag) => toggleEnabled(context, flag));
        for (const path of ['nf4_prequantized_path', 'convrot_prequant_path']) {
            if (contextValue(context, path)) conflicts.push(path);
        }
        if (contextValue(context, 'convrot_weight_source') === 'prequant_checkpoint') conflicts.push('convrot_weight_source');
        conflicts.push(...fp8NetworkConflicts(contextValue(context, 'network_args')));
        if (!conflicts.length) return null;
        return {
            enabled: true, code: 'fp8-config-conflict',
            reason: `FP8 / MXFP8 与 ${conflicts.join('、')} 冲突，请修改原始配置或切换底模计算路径。`,
        };
    }
    const required = fp8RequiredValue(key, context.values);
    if (required === undefined) return null;
    const current = typeof required === 'boolean'
        ? toggleEnabled(context, key) || (key === 'pipeline_parallel' && context.pipelineParallel === true)
        : String(contextValue(context, key, required)).trim().toLowerCase();
    const reason = key === 'pipeline_parallel'
        ? 'FP8 / MXFP8 与流水线并行互斥，请关闭流水线并行或切换底模计算路径。'
        : `FP8 / MXFP8 仅支持冻结底模的 BF16 eager 训练，要求 ${key}=${required}。`;
    return { enabled: current !== required, reason, code: `fp8-${key.replaceAll('_', '-')}` };
}

export function composableInt8FieldAvailability(key, context) {
    const baseCompute = context.baseCompute || contextValue(context, 'base_compute');
    if (!isComposableInt8BaseCompute(baseCompute)) return null;
    if (key === 'base_compute') {
        const conflicts = ['full_fp16', 'train_base', 'unfreeze_base', 'unfrozen', 'dora', 'use_dora']
            .filter((flag) => toggleEnabled(context, flag));
        for (const path of ['nf4_prequantized_path', 'convrot_prequant_path']) {
            if (contextValue(context, path)) conflicts.push(path);
        }
        if (contextValue(context, 'convrot_weight_source') === 'prequant_checkpoint') {
            conflicts.push('convrot_weight_source');
        }
        conflicts.push(...fp8NetworkConflicts(contextValue(context, 'network_args')));
        if (!conflicts.length) return null;
        return {
            enabled: true, code: 'composable-int8-config-conflict',
            reason: `Composable INT8 与 ${conflicts.join('、')} 冲突，请修改原始配置或切换底模计算路径。`,
        };
    }
    if (key === 'mixed_precision') {
        const current = String(contextValue(context, key, 'bf16')).trim().toLowerCase();
        if (current === 'no') {
            return {
                enabled: true, code: 'composable-int8-mixed-precision',
                reason: 'Composable INT8 仅支持 mixed_precision=bf16 或 fp16（不支持全精度 no / fp32）。',
            };
        }
        return null;
    }
    const required = composableInt8RequiredValue(key);
    if (required === undefined) return null;
    const current = typeof required === 'boolean'
        ? toggleEnabled(context, key) || (key === 'pipeline_parallel' && context.pipelineParallel === true)
        : Number(contextValue(context, key, required));
    const reason = key === 'pipeline_parallel'
        ? 'Composable INT8 与流水线并行互斥，请关闭流水线并行或切换底模计算路径。'
        : `Composable INT8 仅支持常驻块的 eager 训练，要求 ${key}=${required}。`;
    return { enabled: current !== required, reason, code: `composable-int8-${key.replaceAll('_', '-')}` };
}

export function jetfireFieldModeSupported(key, values) {
    return !JETFIRE_BACKWARD_FIELD_KEYS.has(key)
        || (values?.jetfire_mode ?? FORM_UI_DEFAULTS.jetfire_mode) === 'bidirectional_int8';
}

// QTIP uses its own INT8 backward even if an imported Jetfire mode requests BF16.
export function isQtipJetfireChild(key, baseCompute, values) {
    return QTIP_JETFIRE_CHILD_KEYS.has(key) || (
        JETFIRE_DX_CACHE_KEYS.has(key) && baseCompute === 'bf16'
        && normalizeBooleanConfigValue('qtip_jetfire', values?.qtip_jetfire)
    );
}

function familyEnabled(family, adapter, method) {
    return {
        lokr: adapter === 'lokr' || method === 'lokr',
        vera: adapter === 'vera' || method === 'vera',
        soft_tokens: method === 'soft_tokens',
        ip_adapter: method === 'ip_adapter',
        easycontrol: method === 'easycontrol',
    }[family] === true;
}

export function resolveConfigAdapterKind(values = {}) {
    const selected = String(values.lora_adapter_kind ?? '').trim().toLowerCase();
    if (LORA_ADAPTER_KINDS.has(selected)) return selected;
    if (normalizeBooleanConfigValue('use_glora', values.use_glora)) return 'glora';
    if (normalizeBooleanConfigValue('use_vera', values.use_vera)) return 'vera';
    if (normalizeBooleanConfigValue('use_lokr', values.use_lokr)) return 'lokr';
    if (normalizeBooleanConfigValue('use_loha', values.use_loha)) return 'loha';
    return 'lora';
}

export function configFieldAvailability(key, context = {}) {
    const method = String(context.method || 'lora').trim().toLowerCase();
    const adapter = String(context.adapter || 'lora').trim().toLowerCase();
    const baseCompute = String(context.baseCompute || contextValue(context, 'base_compute', 'bf16')).trim().toLowerCase();
    const { modelFamily: rawFamily = modelFamilyFromValues(context.values) } = context;
    const modelFamily = normalizeModelFamily(rawFamily);
    const familyCapability = modelFamilyCapability(modelFamily);
    const pipelineParallel = pipelineParallelEnabled(context);
    const ui = familyCapability?.ui_constraints;
    // Quantized text caching does not imply MOSS kernels or real-length cache identity.
    const isMoss = familyCapability?.name === 'moss_image';

    if (key === 'lora_target_preset') {
        return { enabled: true, reason: '', code: null };
    }

    if (baseCompute === 'nf4' && (key === 'pipeline_parallel' || (key === 'base_compute' && pipelineParallel))
        && modelFamilyOptionSupported('base_compute', modelFamily, 'nf4')) {
        return {
            enabled: pipelineParallel,
            reason: `${familyCapability.display_name || modelFamily} 的 NF4 与流水线并行互斥，请关闭流水线并行或切换为 BF16。`,
            code: 'nf4-pipeline-parallel',
        };
    }
    if (key === 'base_compute' || key === 'selective_checkpoint') {
        const compute = key === 'base_compute';
        const options = compute ? ui?.runtime_base_compute : ui?.selective_checkpoint_modes;
        const fallback = compute ? 'bf16' : 'off';
        const current = compute ? baseCompute : contextValue(context, key, fallback);
        if (!Array.isArray(options)) {
            return {
                enabled: String(current).toLowerCase() !== fallback,
                reason: `模型族 ${modelFamily} 未声明 ${key} 能力，请使用 ${fallback}。`,
                code: familyCapability ? 'model-family-constraints-missing' : 'model-family-unknown',
            };
        }
    }

    const task = trainingTaskAvailability(key, context, familyCapability);
    if (task) return task;

    if (key !== 'moss_triton_fusion' || isMoss || choiceEnabled(contextValue(context, key))) {
        const fp8 = fp8FieldAvailability(key, context);
        if (fp8) return fp8;
    }
    const ci8 = composableInt8FieldAvailability(key, context);
    if (ci8) return ci8;

    if (key === 'dit_triton_fusion' && !choiceEnabled(contextValue(context, key, 'off'))) {
        if (pipelineParallel) {
            return unavailable('流水线并行运行时会禁用 Eager Triton 融合。', 'dit-triton-fusion-pipeline-parallel');
        }
        if (toggleEnabled(context, 'torch_compile')) {
            return unavailable('torch_compile 会绕过 Eager Triton 融合。', 'dit-triton-fusion-torch-compile');
        }
    }
    const pipelineCapability = modelFamilyPipelineCapability(modelFamily);
    if (key === 'pipeline_parallel_blocks_to_swap' && pipelineCapability?.supports_stage_block_swap !== true) {
        return unavailable('流水线交换块数仅适用于 Krea-2。', 'pipeline-swap-model-family');
    }
    if (PIPELINE_PARALLEL_FIELD_KEYS.has(key) && pipelineCapability?.configurable !== true) {
        return unavailable(
            `流水线并行尚未为当前模型族 ${modelFamily} 声明分层能力。`,
            'pipeline-parallel-model-family',
        );
    }
    if (PIPELINE_PARALLEL_FIELD_KEYS.has(key) && !modelFamilySupportsPipelineParallel(modelFamily)) {
        if (key === 'pipeline_parallel' && pipelineParallel) {
            return { enabled: true, reason: '', code: null };
        }
        return unavailable(
            `当前模型族 ${modelFamily} 只有流水线分层配置，主训练 runtime 尚未接入，不能启动该模式。`,
            'pipeline-parallel-runtime-unavailable',
        );
    }
    if (key !== 'pipeline_parallel' && PIPELINE_PARALLEL_FIELD_KEYS.has(key) && !pipelineParallel) {
        return unavailable(
            '请先开启流水线并行。',
            'pipeline-parallel-disabled',
        );
    }

    if (!familyCapability && FAMILY_CAPABILITY_FIELD_KEYS.has(key)) {
        return unavailable(
            `未识别模型族 ${modelFamily}；请选择已注册模型族后再编辑该能力字段。`,
            'model-family-unknown',
        );
    }
    if (key === 'nf4_dir1' && !modelFamilyOptionSupported('base_compute', modelFamily, 'nf4')) {
        return {
            enabled: toggleEnabled(context, key),
            code: familyCapability ? 'nf4-model-family' : 'model-family-unknown',
            reason: '当前模型族未声明 NF4 支持，请关闭 NF4 内层 FP16 GEMM。',
        };
    }
    if (key === 'selective_checkpoint_blocks' && !Array.isArray(ui?.selective_checkpoint_modes)) {
        return unavailable('当前模型族未声明选择性重算能力。', 'model-family-constraints-missing');
    }

    if (key === 'moss_te_quantization' && ui?.supports_quantized_text_cache !== true) {
        return {
            ...unavailable('仅用于 MOSS-Image 的冻结文本编码器。', 'moss-te-family'),
            visible: false,
        };
    }
    if (key === 'moss_compute_profile') {
        if (!isMoss) {
            return {
                ...unavailable('MOSS 计算档位仅用于 MOSS-Image。', 'moss-compute-profile-family'),
                visible: false,
            };
        }
        if (pipelineParallel) {
            return unavailable('流水线并行模式下固定走非量化路径，不使用计算档位预设。', 'moss-compute-profile-pipeline-parallel');
        }
    }
    if (key === 'moss_triton_fusion' && !isMoss) {
        return {
            ...unavailable('MOSS Triton 融合算子仅用于 MOSS-Image。', 'moss-triton-fusion-family'),
            visible: false,
        };
    }
    // This token-cap field controls MOSS real-length states and cache identity;
    // other families use their own tokenizer length settings.
    if (key === 'max_token_length' && !isMoss) {
        return {
            ...unavailable('文本编码上限仅用于 MOSS-Image。', 'moss-token-cap-family'),
            visible: false,
        };
    }
    if (key === 'compile_dynamic_seq' || key === 'compile_seq_bands') {
        const constraint = dynamicCompileAvailability(key, context, familyCapability, modelFamily);
        if (constraint) return constraint;
    }
    if (isMoss) {
        // Leave incompatible imports editable so users can restore the required value.
        if (pipelineParallel && Object.hasOwn(MOSS_PP_REQUIRED, key)) {
            const required = MOSS_PP_REQUIRED[key];
            const conflict = !matchesRequiredValue(context, key, required);
            return {
                enabled: conflict,
                reason: `MOSS-Image 流水线并行（PP v0）要求 ${key}=${required}。`
                    + (conflict ? '请恢复该值或关闭流水线并行。' : ''),
                code: 'moss-pipeline-parallel',
            };
        }
        if (key === 'selective_checkpoint_blocks') {
            const blocks = contextValue(context, key);
            return {
                enabled: blocks != null && (typeof blocks !== 'string' || blocks.trim() !== ''),
                reason: 'MOSS-Image 的 every_other / retain_attention 自动管理重算块，不支持指定块编号。请留空。',
                code: 'moss-fixed-contract',
            };
        }
        if ((key === 'timestep_sampling' || key === 'discrete_flow_shift')
            && !matchesRequiredValue(context, 'discrete_flow_shift', 1)
            && String(contextValue(context, 'timestep_sampling', 'uniform')).trim().toLowerCase() !== 'shift') {
            return {
                enabled: true, code: 'moss-flow-shift',
                reason: 'MOSS-Image 仅在 timestep_sampling=shift 时允许调整偏移。请选择 shift 或将 discrete_flow_shift 恢复为 1。',
            };
        }
        if (key === 'gradient_checkpointing' && Number(contextValue(context, 'blocks_to_swap', 0)) > 0
            && toggleEnabled(context, key, true)) {
            return unavailable('MOSS-Image 在 blocks_to_swap > 0 时要求 gradient_checkpointing=true。', 'moss-fixed-contract');
        }
        const fixed = {
            use_vae_cache: [true, 'MOSS-Image 仅支持磁盘 latent 缓存（训练期不在线加载 VAE）。'],
            use_text_cache: [true, 'MOSS-Image 仅支持磁盘文本缓存（训练期不在线加载文本编码器）。'],
            network_train_unet_only: [true, 'MOSS-Image 仅训练 DiT 主干网络，不支持训练文本编码器。'],
            weighted_captions: [false, 'MOSS-Image 暂不支持加权标注（weighted_captions）。'],
            cache_llm_adapter_outputs: [false, 'MOSS-Image 不使用 LLM adapter 缓存。'],
        };
        if (ui?.torch_compile !== true) {
            fixed.torch_compile = [false, 'MOSS-Image 当前目录未开启 torch_compile。'];
        }
        if (ui?.supports_adaptive_swap_capacity !== true) {
            fixed.auto_block_swap = [false, '当前 MOSS-Image 能力目录未开启 AUTO 块交换。'];
        }
        if (ui?.selective_checkpoint_modes?.length === 1 && ui.selective_checkpoint_modes[0] === 'off') {
            fixed.selective_checkpoint = ['off', '当前 MOSS-Image 能力目录未开启选择性重算。'];
        }
        if (Object.prototype.hasOwnProperty.call(fixed, key)) {
            const [required, reason] = fixed[key];
            if (matchesRequiredValue(context, key, required)) return unavailable(reason, 'moss-fixed-contract');
        }
    }

    if (familyCapability?.name === 'krea2_raw') {
        // Keep the original diagnostics only while the catalog still imposes these limits.
        const modes = ui?.compile_inductor_modes;
        const fixedKrea2Values = {
            compile_inductor_mode: !Array.isArray(modes) || (modes.length === 1 && modes[0] === 'default')
                ? ['default', 'Krea-2 仅支持 default Inductor mode。', 'krea2-compile-inductor-mode']
                : null,
            v100_flash_stability: ui?.supports_v100_flash_stability !== true
                ? ['off', 'V100 Flash 稳定性诊断仅适用于 Anima；Krea-2 必须保持 off。', 'krea2-v100-flash-stability']
                : null,
        }[key];
        if (fixedKrea2Values) {
            const [requiredValue, reason, code] = fixedKrea2Values;
            const currentValue = contextValue(context, key, requiredValue);
            return String(currentValue ?? '').trim().toLowerCase() === requiredValue
                ? unavailable(reason, code)
                : { enabled: true, reason: '', code: null };
        }
    }

    if (key === 'lora_adapter_kind') {
        if (!LORA_ADAPTER_METHODS.has(method)) {
            return unavailable(
                `当前方法为 ${METHOD_LABELS[method] || method}，不使用 LoRA Adapter 变体。`,
                'method-context',
            );
        }
    }

    if (key === 'max_train_steps' && context.maxTrainEpochsConfigured === true) {
        return unavailable(
            'max_train_epochs 已设置；训练端会按当前数据集重新计算并覆盖 max_train_steps。',
            'epochs-override-steps',
        );
    }

    if (
        ['network_dim', 'network_alpha'].includes(key)
        && context.dimFromWeights === true
        && String(context.networkWeights || '').trim()
    ) {
        return unavailable(
            '已开启从热启动权重读取维度；训练端会使用检查点中的 rank/alpha。',
            'weights-override-dimensions',
        );
    }

    if (ui) {
        const displayName = familyCapability?.display_name || modelFamily;
        const fixedByUi = {
            torch_compile: ui.torch_compile === false
                ? [false, `${displayName} 暂不支持 torch.compile。`, 'family-torch-compile-unsupported']
                : null,
            compile_inductor_mode: Array.isArray(ui.compile_inductor_modes)
                && ui.compile_inductor_modes.length === 1
                ? [ui.compile_inductor_modes[0], `${displayName} 仅支持 ${ui.compile_inductor_modes[0]} Inductor mode。`, 'family-compile-inductor-mode']
                : null,
            v100_flash_stability: ui.supports_v100_flash_stability === false
                ? ['off', `${displayName} 不支持 V100 Flash 稳定性诊断。`, 'family-v100-flash-stability-unsupported']
                : null,
            selective_checkpoint: Array.isArray(ui.selective_checkpoint_modes)
                && ui.selective_checkpoint_modes.length === 1
                ? [ui.selective_checkpoint_modes[0], `${displayName} 仅支持选择性重算模式 ${ui.selective_checkpoint_modes[0]}。`, 'family-selective-checkpoint-mode']
                : null,
            cpu_offload_checkpointing: ui.supports_checkpoint_offload === false
                ? [false, `${displayName} 不支持激活检查点 CPU 卸载。`, 'family-checkpoint-offload-unsupported']
                : null,
            unsloth_offload_checkpointing: ui.supports_checkpoint_offload === false
                ? [false, `${displayName} 不支持 Unsloth 检查点卸载。`, 'family-checkpoint-offload-unsupported']
                : null,
            auto_block_swap: ui.supports_adaptive_swap_capacity === false
                ? [false, `${displayName} 尚未实现 AUTO 块交换。`, 'family-auto-block-swap-unsupported']
                : null,
        }[key];
        if (fixedByUi) {
            const [requiredValue, reason, code] = fixedByUi;
            const currentValue = contextValue(context, key, requiredValue);
            const isCurrentValueFixed = typeof requiredValue === 'boolean'
                ? normalizeBooleanConfigValue(key, currentValue, false) === requiredValue
                : String(currentValue ?? '').trim().toLowerCase() === requiredValue;
            return isCurrentValueFixed
                ? unavailable(reason, code)
                : { enabled: true, reason: '', code: null };
        }
    }

    if (COMPILE_CHILD_KEYS.has(key) && !toggleEnabled(context, 'torch_compile', true)) {
        return unavailable('请先启用 torch.compile。', 'torch-compile-disabled');
    }
    if (key === 'compile_seq_bands' && !toggleEnabled(context, 'compile_dynamic_seq')) {
        return unavailable('请先启用动态序列编译。', 'compile-dynamic-seq-disabled');
    }

    if (key === 'selective_checkpoint_blocks'
        && !choiceEnabled(contextValue(context, 'selective_checkpoint', 'off'))) {
        return unavailable('请先选择一种选择性重算模式。', 'selective-checkpoint-disabled');
    }

    if (key === 'blocks_to_swap' && toggleEnabled(context, 'auto_block_swap')) {
        return unavailable('本次运行由 AUTO 校准；保留此手动值供关闭 AUTO 后使用。', 'auto-block-swap-enabled');
    }
    if (key === 'qwen_sample_blocks_to_swap'
        && String(contextValue(context, 'qwen_sample_swap_mode', 'inherit')).trim().toLowerCase() !== 'custom') {
        return unavailable('请先选择“自定义”预览块交换。', 'qwen-preview-swap-inherit');
    }
    if (['auto_block_swap_mode', 'auto_block_swap_interval', 'auto_block_swap_max_trials', 'auto_block_swap_timeout', 'auto_block_swap_swap_io_limit_mb', 'auto_block_swap_vram_reserve_percent', 'auto_block_swap_preference'].includes(key)
        && !toggleEnabled(context, 'auto_block_swap')) {
        return unavailable('请先启用 AUTO 块交换。', 'auto-block-swap-disabled');
    }
    const dynamicSwap = contextValue(context, 'auto_block_swap_mode', 'startup') === 'dynamic';
    if (key === 'auto_block_swap_interval' && !dynamicSwap) {
        return unavailable('仅用于 dynamic 模式。', 'dynamic-swap-disabled');
    }
    if (key === 'auto_block_swap_max_trials' && dynamicSwap) {
        return unavailable('dynamic 不运行启动候选搜索。', 'startup-swap-disabled');
    }
    if (['auto_block_swap_mode', 'auto_block_swap_interval'].includes(key)
        && ui?.supports_dynamic_auto_swap !== true && !dynamicSwap) {
        return unavailable('动态调整当前仅支持 Krea-2。', 'dynamic-swap-family');
    }
    if (BLOCK_SWAP_CHILD_KEYS.has(key)
        && !toggleEnabled(context, 'auto_block_swap')
        && !(Number(contextValue(context, 'blocks_to_swap', 0)) > 0)) {
        return unavailable('请先设置大于 0 的 block swap 数量。', 'block-swap-disabled');
    }

    const int8ChildKey = BLOCK_SWAP_INT8_FUSED_KEYS.has(key)
        || key === 'block_swap_int8_restore_chunk_rows';
    if (key === 'block_swap_int8_restore_mode' || int8ChildKey) {
        const transferDtype = String(contextValue(context, 'block_swap_transfer_dtype', 'bf16') ?? 'bf16')
            .trim()
            .toLowerCase();
        if (transferDtype !== 'int8') {
            return unavailable(
                '请先把传输精度切换为 int8（实验性：流量减半，约 1% loss 偏移）。',
                'block-swap-int8-disabled',
            );
        }
        const int8RestoreMode = String(contextValue(context, 'block_swap_int8_restore_mode', 'fused') ?? 'fused')
            .trim()
            .toLowerCase();
        if (BLOCK_SWAP_INT8_FUSED_KEYS.has(key) && int8RestoreMode !== 'fused') {
            return unavailable('仅 INT8 恢复模式 = fused 使用该参数。', 'block-swap-int8-not-fused');
        }
        if (key === 'block_swap_int8_restore_chunk_rows' && int8RestoreMode !== 'reuse_storage') {
            return unavailable('仅 INT8 恢复模式 = reuse_storage 使用该参数。', 'block-swap-int8-not-reuse');
        }
    }

    if (key === 'block_swap_disk_slab_dir' || BLOCK_SWAP_DISK_SLAB_CHILD_KEYS.has(key)) {
        if (dynamicSwap && toggleEnabled(context, 'auto_block_swap')) {
            return unavailable('硬盘 Slab 卸载不支持动态换块。', 'block-swap-disk-dynamic');
        }
        const transferDtype = String(contextValue(context, 'block_swap_transfer_dtype', 'bf16') ?? 'bf16')
            .trim()
            .toLowerCase();
        if (!['bf16', 'bfloat16'].includes(transferDtype)) {
            return unavailable(
                '硬盘 Slab 卸载当前仅支持传输精度 = bf16。',
                'block-swap-disk-transfer-dtype',
            );
        }
        const restoreMode = String(contextValue(context, 'block_swap_restore_mode', 'slab') ?? 'slab')
            .trim()
            .toLowerCase();
        if (restoreMode !== 'slab') {
            return unavailable(
                '硬盘 Slab 卸载要求块交换恢复路径 = slab。',
                'block-swap-disk-restore-mode',
            );
        }
        if (BLOCK_SWAP_DISK_SLAB_CHILD_KEYS.has(key)) {
            const diskDir = String(contextValue(context, 'block_swap_disk_slab_dir', '') ?? '')
                .trim()
                .toLowerCase();
            if (['', 'off', 'none', 'false', '0'].includes(diskDir)) {
                return unavailable(
                    '请先填写硬盘 Slab 卸载目录（block_swap_disk_slab_dir）。',
                    'block-swap-disk-disabled',
                );
            }
        }
    }

    const probeParent = PROBE_PARENT_BY_KEY.get(key);
    if (probeParent && !choiceEnabled(contextValue(context, probeParent, 'off'))) {
        return unavailable(`请先启用 ${probeParent}。`, 'probe-disabled');
    }

    const cacheParent = CACHE_PARENT_BY_KEY.get(key);
    if (cacheParent && !toggleEnabled(context, cacheParent[0])) {
        return unavailable(`请先启用${cacheParent[1]}。`, cacheParent[2]);
    }

    if (CONVROT_FIELD_KEYS.has(key)) {
        if (!['w8a16_convrot', 'w8a8_convrot'].includes(baseCompute)) {
            return unavailable(
                `当前基础计算类型为 ${baseCompute}；ConvRot 仅适用于 W8A16 或 W8A8。请先切换基础计算类型。`,
                'convrot-base-compute',
            );
        }
        if (!modelFamilyOptionSupported('base_compute', modelFamily, baseCompute)) {
            return unavailable('当前模型族未声明该 ConvRot 路径支持。', 'convrot-model-family');
        }
    }
    const qtipChild = isQtipJetfireChild(key, baseCompute, context.values);
    if (JETFIRE_FIELD_KEYS.has(key) && !qtipChild) {
        if (!isJetfireBaseCompute(baseCompute)) {
            return unavailable('请先将底模计算路径切换为 Block INT8（Jetfire）。', 'jetfire-base-compute');
        }
        if (!modelFamilyOptionSupported('base_compute', modelFamily, 'w8a8_jetfire')) {
            return unavailable('当前模型族未声明 Block INT8（Jetfire）支持。', 'jetfire-model-family');
        }
        if (!jetfireFieldModeSupported(key, context.values)) {
            return unavailable('仅在 Jetfire 双向 INT8（bidirectional_int8）模式下生效。', 'jetfire-backward-mode');
        }
    }
    if (key === 'qtip_jetfire' || qtipChild) {
        const parent = key === 'qtip_jetfire';
        const active = toggleEnabled(context, 'qtip_jetfire');
        const supported = ui?.supports_qtip_runtime ?? QTIP_RUNTIME_FAMILIES.has(familyCapability?.name);
        if (supported !== true) {
            return {
                visible: parent,
                enabled: parent && active,
                code: 'qtip-jetfire-model-family',
                reason: active ? '当前模型族不支持 QTIP 权重，请关闭 QTIP + Block INT8。' : '当前模型族不支持 QTIP 权重。',
            };
        }
        if (parent && baseCompute !== 'bf16') {
            return {
                enabled: active,
                code: 'qtip-jetfire-base-compute',
                reason: 'QTIP 预量化权重要求 base_compute="bf16"，请将底模计算路径切换为 BF16 标准计算。',
            };
        }
        if (!parent && !active) {
            return { ...unavailable('请先开启 QTIP + Block INT8。', 'qtip-jetfire-disabled'), visible: false };
        }
    }

    const methodScope = METHOD_SCOPED_CONFIG_FORM_FIELDS.get(key);
    if (methodScope && !methodScope.has(method)) {
        const expected = [...methodScope].map((name) => METHOD_LABELS[name] || name).join('、');
        return unavailable(`该参数仅适用于 ${expected}，当前方法为 ${METHOD_LABELS[method] || method}。`, 'method-scope');
    }

    if (SPD_UI_DEFAULT_FIELDS.has(key) && !SHARED_METHOD_FIELD_KEYS.has(key) && method !== 'spd') {
        return unavailable(`该参数属于 SPD 实验，当前方法为 ${METHOD_LABELS[method] || method}。切换到 SPD 后可编辑。`, 'spd-method');
    }

    if (
        CHIMERA_UI_DEFAULT_FIELDS.has(key)
        && !SHARED_METHOD_FIELD_KEYS.has(key)
        && key !== 'use_chimera_hydra'
        && method !== 'chimera'
    ) {
        return unavailable(`该参数属于 ChimeraHydra，当前方法为 ${METHOD_LABELS[method] || method}。切换方法后可编辑。`, 'chimera-method');
    }

    if (IP_ADAPTER_UI_DEFAULT_FIELDS.has(key) && method !== 'ip_adapter') {
        return unavailable(`该参数属于 IP-Adapter，当前方法为 ${METHOD_LABELS[method] || method}。切换方法后可编辑。`, 'ip-adapter-method');
    }

    const spec = NETWORK_ARG_FIELD_MAP.get(key);
    if (spec && !familyEnabled(spec.family, adapter, method)) {
        return unavailable(`该参数属于 ${FAMILY_LABELS[spec.family] || spec.family}，当前适配器为 ${FAMILY_LABELS[adapter] || adapter}。`, 'adapter-family');
    }

    if (LOKR_SCOPED_FIELD_KEYS.has(key) && adapter !== 'lokr') {
        return unavailable(`该参数仅适用于 LoKr，当前适配器为 ${FAMILY_LABELS[adapter] || adapter}。请先启用 LoKr。`, 'lokr-adapter');
    }

    if (VERA_SCOPED_FIELD_KEYS.has(key) && adapter !== 'vera') {
        return unavailable(`该参数仅适用于 VeRA，当前适配器为 ${FAMILY_LABELS[adapter] || adapter}。请先启用 VeRA。`, 'vera-adapter');
    }

    if (key === 'dora_wd' && adapter !== 'lora') {
        return unavailable(`DoRA 权重衰减仅适用于普通 LoRA，当前适配器为 ${FAMILY_LABELS[adapter] || adapter}。`, 'dora-adapter');
    }

    return { enabled: true, reason: '', code: null };
}
