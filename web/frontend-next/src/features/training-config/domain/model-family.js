import { normalizeBooleanConfigValue } from './config-field-types.js';
import { FALLBACK_MODEL_FAMILIES } from './model-family-snapshot.generated.js';

export { FALLBACK_MODEL_FAMILIES };

let capabilityByFamily = new Map();
let canonicalByAlias = new Map();
let capabilityLoadPromise = null;

function itemsFromPayload(payload) {
    if (Array.isArray(payload)) return payload;
    if (payload && Array.isArray(payload.items)) return payload.items;
    return [];
}

export function configureModelFamilyCapabilities(payload) {
    const items = itemsFromPayload(payload);
    if (!items.length) throw new Error('model-family capability catalog is empty');

    const nextCapabilities = new Map();
    const nextAliases = new Map();
    items.forEach((item) => {
        const name = String(item?.name || '').trim().toLowerCase().replaceAll('-', '_');
        if (!name) return;
        const normalized = { ...item, name };
        nextCapabilities.set(name, normalized);
        [name, ...(Array.isArray(item.aliases) ? item.aliases : [])].forEach((alias) => {
            const key = String(alias || '').trim().toLowerCase().replaceAll('-', '_');
            if (key) nextAliases.set(key, name);
        });
    });
    if (!nextCapabilities.size) {
        throw new Error('model-family capability catalog has no valid entries');
    }
    capabilityByFamily = nextCapabilities;
    canonicalByAlias = nextAliases;
    return [...capabilityByFamily.values()];
}

configureModelFamilyCapabilities(FALLBACK_MODEL_FAMILIES);

export async function loadModelFamilyCapabilities(api) {
    if (typeof api !== 'function') throw new TypeError('api must be a function');
    if (!capabilityLoadPromise) {
        capabilityLoadPromise = Promise.resolve()
            .then(() => api('/api/config/model-families'))
            .then((payload) => configureModelFamilyCapabilities(payload))
            .catch((error) => {
                capabilityLoadPromise = null;
                console.warn('[model-family] capability catalog unavailable; using fallback', error);
                return [...capabilityByFamily.values()];
            });
    }
    return capabilityLoadPromise;
}

export function normalizeModelFamily(value) {
    const normalized = String(value ?? '').trim().toLowerCase().replaceAll('-', '_');
    return canonicalByAlias.get(normalized) || normalized;
}

export function modelFamilyFromValues(values, fallback = 'anima') {
    if (values && Object.prototype.hasOwnProperty.call(values, 'model_family')) {
        return String(values.model_family ?? '');
    }
    return fallback;
}

export function modelFamilyCapabilities() {
    return [...capabilityByFamily.values()];
}

export function modelFamilyCapability(value) {
    return capabilityByFamily.get(normalizeModelFamily(value)) || null;
}

export function modelFamilyCacheConstraints(value) {
    const capability = modelFamilyCapability(value);
    const ui = capability?.ui_constraints;
    const variants = Array.isArray(ui?.text_cache_quantization_variants)
        ? ui.text_cache_quantization_variants.map((variant) => String(variant).trim().toLowerCase()).filter(Boolean)
        : [];
    return {
        supportsTextCacheQuantization: ui?.supports_quantized_text_cache === true,
        textCacheQuantizationVariants: variants,
        supportsTextCacheTokenLimit: String(capability?.text_cache_schema || '').endsWith('_v2'),
    };
}

export function modelFamilyPipelineCapability(value) {
    return modelFamilyCapability(value)?.pipeline_parallel || null;
}

export function modelFamilySupportsPipelineParallel(value) {
    const capability = modelFamilyPipelineCapability(value);
    return capability?.configurable === true && capability?.runtime_available === true;
}

function taskFromContext(context) {
    if (typeof context === 'string') return context.trim().toLowerCase();
    const values = context?.values && typeof context.values === 'object' ? context.values : context;
    const task = context?.task ?? values?.qwen_image_2_1_task ?? values?.qwen_task;
    return String(task ?? 't2i').trim().toLowerCase();
}

function qwenSupportedNetworkSpecs(capability) {
    const specs = capability?.supported_network_specs;
    if (Array.isArray(specs)) {
        return specs.map((spec) => String(spec).trim().toLowerCase()).filter(Boolean);
    }
    // Older capability payloads only exposed plain_lora_only. Keep that
    // contract conservative until the backend publishes explicit variants.
    return ['lora'];
}

function hasTaskRestrictedNetworkContract(capability) {
    return Boolean(capability?.training_task_key)
        || (Array.isArray(capability?.supported_tasks)
            && capability.supported_tasks.includes('edit')
            && capability.plain_lora_only !== true)
        // Keep older Qwen capability payloads conservative until they expose task metadata.
        || capability?.name === 'qwen_image_2_1';
}

function trainingTaskSupported(capability, task) {
    if (!hasTaskRestrictedNetworkContract(capability)) return false;
    if (Array.isArray(capability.supported_tasks)) return capability.supported_tasks.includes(task);
    // Older Qwen payloads omitted supported_tasks together with task metadata.
    if (capability?.name === 'qwen_image_2_1') return ['t2i', 'edit'].includes(task);
    return true;
}

function taskRestrictedNetworkVariantSupported(capability, context, variant) {
    const task = taskFromContext(context);
    if (!trainingTaskSupported(capability, task)) {
        return variant === 'lora';
    }
    return qwenSupportedNetworkSpecs(capability).includes(variant);
}

export function pipelineParallelEnabled(context) {
    return context?.pipelineParallel === true
        || normalizeBooleanConfigValue('pipeline_parallel', (context?.values ?? context)?.pipeline_parallel);
}

export function isJetfireBaseCompute(value) {
    return ['w8a8_jetfire', 'jetfire', 'blockint8', 'block_int8'].includes(String(value).trim().toLowerCase());
}

export function isComposableInt8BaseCompute(value) {
    return ['composable_int8', 'w8a8_composable', 'composableint8', 'composable-int8'].includes(
        String(value).trim().toLowerCase(),
    );
}

export function composableInt8RequiredValue(key) {
    if (['torch_compile', 'pipeline_parallel', 'nf4_dir1', 'dora_wd', 'auto_block_swap'].includes(key)) return false;
    if (key === 'blocks_to_swap') return 0;
    return undefined;
}

export function isFp8BaseCompute(value) {
    return ['w8a8_fp8', 'w8a8_mxfp8', 'fp8', 'mxfp8'].includes(String(value).trim().toLowerCase());
}

export function fp8RequiredValue(key, values) {
    if (key === 'mixed_precision' || key === 'precision_preference') return 'bf16';
    if (key === 'block_swap_transfer_dtype' && Number(values?.blocks_to_swap) > 0) return 'bf16';
    if (key === 'dit_triton_fusion' || key === 'moss_triton_fusion') return 'off';
    if (['torch_compile', 'pipeline_parallel', 'nf4_dir1', 'dora_wd'].includes(key)) return false;
    return undefined;
}

export function modelFamilyOptionSupported(fieldKey, family, option, context) {
    if (fieldKey === 'auto_block_swap_preference' && option === 'ram') {
        const cap = modelFamilyCapability(family);
        return cap?.ui_constraints?.supports_auto_swap_ram_preference === true;
    }
    const capability = modelFamilyCapability(family);
    const value = String(option ?? '').trim();
    const lower = value.toLowerCase();
    const ui = capability?.ui_constraints || null;
    const compute = context?.baseCompute ?? (context?.values ?? context)?.base_compute;
    if (fieldKey === 'pipeline_parallel' && String(compute).trim().toLowerCase() === 'nf4') {
        return ['false', 'off', '0'].includes(lower);
    }
    if (isFp8BaseCompute(context?.values?.base_compute)) {
        const required = fp8RequiredValue(fieldKey, context.values);
        if (required !== undefined && lower !== String(required)) return false;
    }
    if (isComposableInt8BaseCompute(context?.values?.base_compute)) {
        const required = composableInt8RequiredValue(fieldKey);
        if (required !== undefined && lower !== String(required)) return false;
        if (fieldKey === 'mixed_precision' && lower === 'no') return false;
        if (fieldKey === 'precision_preference' && lower === 'fp32') return false;
    }
    if (fieldKey === 'base_compute') {
        if (lower === 'nf4' && pipelineParallelEnabled(context)) return false;
        return Array.isArray(ui?.runtime_base_compute)
            ? ui.runtime_base_compute.includes(lower) : lower === 'bf16';
    }
    if (fieldKey === 'selective_checkpoint') {
        return Array.isArray(ui?.selective_checkpoint_modes)
            ? ui.selective_checkpoint_modes.includes(lower) : lower === 'off';
    }
    if (fieldKey === 'qwen_image_2_1_task') {
        return hasTaskRestrictedNetworkContract(capability) && trainingTaskSupported(capability, lower);
    }
    // The shared option list includes two sampling modes specific to MOSS.
    if (fieldKey === 'timestep_sampling' && capability?.name !== 'moss_image'
        && (lower === 'logit_normal' || lower === 'clean_end')) return false;
    if (!capability) {
        return !['attn_mode', 'network_module', 'lora_adapter_kind'].includes(fieldKey);
    }
    // Training previews have their own sampler contract, separate from standalone inference.
    if (fieldKey === 'sample_sampler' && Array.isArray(ui?.supported_preview_samplers)) {
        return ui.supported_preview_samplers.includes(lower);
    }
    if (ui) {
        if (fieldKey === 'attn_mode' && Array.isArray(ui.accepted_attention_modes)) {
            return ui.accepted_attention_modes.includes(lower);
        }
        if (fieldKey === 'compile_inductor_mode' && Array.isArray(ui.compile_inductor_modes) && ui.compile_inductor_modes.length) {
            return ui.compile_inductor_modes.includes(lower);
        }
        if (fieldKey === 'block_swap_transfer_dtype' && Array.isArray(ui.block_swap_transfer_dtypes)) {
            return ui.block_swap_transfer_dtypes.includes(lower);
        }
        if (fieldKey === 'dora_wd' && capability.plain_lora_only === true) {
            return ['false', 'off', '0'].includes(lower);
        }
        if (fieldKey === 'v100_flash_stability' && ui.supports_v100_flash_stability === false) {
            return lower === 'off';
        }
    }
    if (capability.name === 'moss_image') {
        const pp = pipelineParallelEnabled(context);
        const fixedOptions = {
            lora_adapter_kind: Array.isArray(capability.supported_network_specs)
                ? capability.supported_network_specs : ['lora'],
            network_module: ['networks.lora_anima'],
            mixed_precision: ['bf16', 'fp16', 'no'], precision_preference: ['bf16', 'fp16', 'fp32'],
            moss_te_quantization: modelFamilyCacheConstraints(capability.name).textCacheQuantizationVariants,
            moss_compute_profile: ['jetfire_fused_sr', 'qtip_4b_jetfire', 'jetfire_pure', 'bf16', 'custom'],
            moss_triton_fusion: ['off', 'all', 'situ', 'norm'],
            loss_type: pp ? ['l2'] : ['l2', 'huber', 'smooth_l1'],
            timestep_sampling: pp ? ['uniform'] : ['uniform', 'shift', 'logit_normal', 'clean_end'],
            weighting_scheme: pp ? ['none'] : ['none', 'sigma_sqrt', 'cosmap', 'min_snr', 'p2'],
            router_source: ['none'],
        }[fieldKey];
        if (fixedOptions) return fixedOptions.includes(lower);
        if (['use_moe_style', 'route_per_layer', 'dora_wd', 'use_ortho'].includes(fieldKey)) {
            return ['false', 'off', 'none', '0'].includes(lower);
        }
    }
    if (fieldKey === 'attn_mode') {
        return (capability.supported_attention_modes || []).includes(lower);
    }
    if (hasTaskRestrictedNetworkContract(capability)) {
        if (fieldKey === 'lora_adapter_kind') return taskRestrictedNetworkVariantSupported(capability, context, lower);
        if (fieldKey === 'network_module') return value === 'networks.lora_anima';
        if (fieldKey === 'use_moe_style') return ['false', 'none', 'off', '0'].includes(value.toLowerCase());
        if (fieldKey === 'router_source') return value.toLowerCase() === 'none';
        if (fieldKey === 'route_per_layer') return ['false', 'off', '0'].includes(value.toLowerCase());
        if (fieldKey === 'dora_wd' || fieldKey === 'use_ortho') return ['false', 'off', '0'].includes(value.toLowerCase());
        if (fieldKey === 'use_loha' || fieldKey === 'use_lokr') {
            return ['false', 'off', '0'].includes(lower)
                || (['true', 'on', '1'].includes(lower)
                    && taskRestrictedNetworkVariantSupported(capability, context, fieldKey.slice(4)));
        }
    }
    // Variant selection is open; concrete network/forward contracts validate execution.
    return true;
}

export function modelFamilySelectOptions(fieldKey, family, options, currentValue, context) {
    const supported = (Array.isArray(options) ? options : []).filter((option) => (
        modelFamilyOptionSupported(fieldKey, family, option, context)
    ));
    if (
        currentValue !== null
        && currentValue !== undefined
        && !supported.some((option) => String(option) === String(currentValue))
    ) {
        supported.push(currentValue);
    }
    return supported.map((value) => ({
        value,
        supported: modelFamilyOptionSupported(fieldKey, family, value, context),
    }));
}

export function isKrea2ModelFamily(value) {
    return normalizeModelFamily(value) === 'krea2_raw';
}
