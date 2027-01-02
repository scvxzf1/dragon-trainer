import { FORM_UI_DEFAULTS, NETWORK_ARG_FIELD_MAP } from './defaults.js';
import { coerceNetworkArgValue, formatNetworkArg, parseNetworkArgEntry } from './network-args.js';
import { loraAdapterFlagsForKind, loraAdapterKindFromConfig, precisionPreferenceFromConfig, precisionPreferencePatch } from './config-value-helpers.js';
import { isBooleanConfigField, normalizeBooleanConfigValue } from './config-field-types.js';
import { isComposableInt8BaseCompute, isJetfireBaseCompute } from './model-family.js';

function networkArgMap(config) {
    const entries = Array.isArray(config?.network_args) ? config.network_args : [];
    return new Map(entries.map(parseNetworkArgEntry).filter(Boolean).map((item) => [item.arg, item.value]));
}

export const MOSS_COMPUTE_PROFILES = Object.freeze({
    jetfire_fused_sr: Object.freeze({
        base_compute: 'w8a8_jetfire',
        qtip_jetfire: false,
        jetfire_mode: 'bidirectional_int8',
        jetfire_scope: 'main_blocks',
        jetfire_backward_scale: 'fp32',
        jetfire_stochastic_rounding: true,
        jetfire_fused_nonlinear: true,
        moss_triton_fusion: 'all',
    }),
    qtip_4b_jetfire: Object.freeze({
        base_compute: 'bf16',
        qtip_jetfire: true,
        qtip_jetfire_scale: 'e8m0',
        qtip_jetfire_backward_scale: 'fp32',
        qtip_jetfire_stochastic_rounding: true,
        qtip_jetfire_shared_qkv: true,
        moss_triton_fusion: 'all',
        gradient_checkpointing: false,
        selective_checkpoint: 'retain_attention',
    }),
    jetfire_pure: Object.freeze({
        base_compute: 'w8a8_jetfire',
        qtip_jetfire: false,
        jetfire_mode: 'bidirectional_int8',
        jetfire_scope: 'main_blocks',
        jetfire_backward_scale: 'fp32',
        jetfire_stochastic_rounding: false,
        jetfire_fused_nonlinear: false,
        moss_triton_fusion: 'off',
    }),
    bf16: Object.freeze({
        base_compute: 'bf16',
        qtip_jetfire: false,
        jetfire_mode: 'bidirectional_int8',
        jetfire_scope: 'main_blocks',
        jetfire_backward_scale: 'fp32',
        jetfire_stochastic_rounding: false,
        jetfire_fused_nonlinear: false,
        moss_triton_fusion: 'off',
    }),
});

export function isMossFamilyName(value) {
    return ['moss', 'moss_image', 'moss-image'].includes(String(value ?? '').trim().toLowerCase());
}

export function inferMossComputeProfile(config) {
    if (normalizeBooleanConfigValue('qtip_jetfire', config?.qtip_jetfire, false)) {
        // Missing or invalid booleans must fail the match, even for gradient_checkpointing=false.
        const matches = Object.entries(MOSS_COMPUTE_PROFILES.qtip_4b_jetfire).every(([key, expected]) =>
            typeof expected === 'boolean'
                ? normalizeBooleanConfigValue(key, config[key], !expected) === expected
                : String(config[key] ?? '').trim().toLowerCase() === expected);
        return matches ? 'qtip_4b_jetfire' : 'custom';
    }
    const rawCompute = config?.base_compute;
    const hasCompute = rawCompute !== undefined && rawCompute !== null && rawCompute !== '';
    const compute = hasCompute
        ? (isJetfireBaseCompute(rawCompute) ? 'w8a8_jetfire' : String(rawCompute).trim().toLowerCase())
        : 'w8a8_jetfire';
    const fusion = String(config?.moss_triton_fusion ?? 'off').trim().toLowerCase() || 'off';
    if (compute === 'bf16') return fusion === 'off' ? 'bf16' : 'custom';
    if (compute !== 'w8a8_jetfire') return 'custom';
    const mode = String(config?.jetfire_mode ?? 'bidirectional_int8').trim().toLowerCase() || 'bidirectional_int8';
    const scope = String(config?.jetfire_scope ?? 'main_blocks').trim().toLowerCase() || 'main_blocks';
    const bscale = String(config?.jetfire_backward_scale ?? 'fp32').trim().toLowerCase() || 'fp32';
    if (mode !== 'bidirectional_int8' || scope !== 'main_blocks' || bscale !== 'fp32') return 'custom';
    const sr = normalizeBooleanConfigValue('jetfire_stochastic_rounding', config?.jetfire_stochastic_rounding, false);
    const fused = normalizeBooleanConfigValue('jetfire_fused_nonlinear', config?.jetfire_fused_nonlinear, false);
    if (sr && fused && fusion === 'all') return 'jetfire_fused_sr';
    if (!sr && !fused && fusion === 'off') return 'jetfire_pure';
    return 'custom';
}

function mossRecommendedDefault(key, config) {
    if (!isMossFamilyName(config?.model_family)) return undefined;
    if (normalizeBooleanConfigValue('pipeline_parallel', config?.pipeline_parallel, false)) return undefined;
    const rawCompute = config?.base_compute;
    const hasCompute = rawCompute !== undefined && rawCompute !== null && rawCompute !== '';
    const effectiveCompute = hasCompute
        ? (isJetfireBaseCompute(rawCompute)
            ? 'w8a8_jetfire'
            : (isComposableInt8BaseCompute(rawCompute) ? 'composable_int8' : String(rawCompute).trim().toLowerCase()))
        : 'w8a8_jetfire';
    if (key === 'moss_compute_profile') {
        const effective = {
            ...config,
            base_compute: effectiveCompute,
            jetfire_stochastic_rounding: config?.jetfire_stochastic_rounding ?? (effectiveCompute === 'w8a8_jetfire'),
            jetfire_fused_nonlinear: config?.jetfire_fused_nonlinear ?? (effectiveCompute === 'w8a8_jetfire'),
            moss_triton_fusion: config?.moss_triton_fusion ?? ((effectiveCompute === 'bf16' || effectiveCompute === 'w8a8_jetfire' || effectiveCompute === 'composable_int8') ? 'all' : 'off'),
        };
        return inferMossComputeProfile(effective);
    }
    if (key === 'base_compute') return 'w8a8_jetfire';
    if (effectiveCompute === 'w8a8_jetfire') {
        if (key === 'jetfire_stochastic_rounding') return true;
        if (key === 'jetfire_fused_nonlinear') return true;
    }
    if (key === 'moss_triton_fusion' && (effectiveCompute === 'bf16' || effectiveCompute === 'w8a8_jetfire' || effectiveCompute === 'composable_int8')) {
        return 'all';
    }
    return undefined;
}

export function displayConfigValue(key, config) {
    if (key === 'caption_tag_dropout_rate' && ['moss', 'moss_image', 'moss-image'].includes(config?.model_family)
        && !normalizeBooleanConfigValue('use_shuffled_caption_variants', config?.use_shuffled_caption_variants)) {
        return config[key] ?? 0;
    }
    if (config?.[key] === undefined || config?.[key] === null || config?.[key] === '') {
        const mossDefault = mossRecommendedDefault(key, config);
        if (mossDefault !== undefined) return mossDefault;
    }
    if (key === 'sample_vae_decode') return config?.sample_vae_decode ?? config?.qwen_sample_vae_decode ?? FORM_UI_DEFAULTS.sample_vae_decode;
    if (key === 'lora_adapter_kind') return loraAdapterKindFromConfig(config);
    if (key === 'precision_preference') return precisionPreferenceFromConfig(config);
    if (key === 'base_compute' && isJetfireBaseCompute(config?.base_compute)) return 'w8a8_jetfire';
    if (key === 'base_compute' && isComposableInt8BaseCompute(config?.base_compute)) return 'composable_int8';
    const spec = NETWORK_ARG_FIELD_MAP.get(key);
    if (spec) {
        const args = networkArgMap(config);
        const fallback = Object.prototype.hasOwnProperty.call(config || {}, spec.key)
            ? config[spec.key]
            : spec.default;
        return coerceNetworkArgValue(args.has(spec.arg) ? args.get(spec.arg) : fallback, spec);
    }
    if (isBooleanConfigField(key, config?.[key])) {
        return normalizeBooleanConfigValue(key, config?.[key]);
    }
    return config?.[key] ?? FORM_UI_DEFAULTS[key] ?? '';
}

export function serializeConfigValue(input, originalValue) {
    if (input.classList?.contains?.('dragon-toggle')) return input.dataset.checked === 'true';
    if (Array.isArray(originalValue)) {
        return input.value.split(/\n/).map((item) => item.trim()).filter(Boolean);
    }
    if (input.type === 'checkbox') return input.checked;
    if (typeof originalValue === 'boolean' || isBooleanConfigField(input.dataset?.key, originalValue)) {
        return normalizeBooleanConfigValue(input.dataset?.key, input.value, originalValue);
    }
    if (typeof originalValue === 'number' || input.type === 'number') {
        return input.value === '' ? '' : Number(input.value);
    }
    return input.value;
}

export function prepareConfigPatch(changedValues, originalConfig) {
    const patch = { ...changedValues };
    if (isJetfireBaseCompute(patch.base_compute)) patch.base_compute = 'w8a8_jetfire';
    if (isComposableInt8BaseCompute(patch.base_compute)) patch.base_compute = 'composable_int8';
    if ('lora_adapter_kind' in patch) {
        Object.assign(patch, loraAdapterFlagsForKind(patch.lora_adapter_kind));
        delete patch.lora_adapter_kind;
    }
    if ('precision_preference' in patch) {
        Object.assign(patch, precisionPreferencePatch(patch.precision_preference, originalConfig));
        delete patch.precision_preference;
    }
    mergeNetworkArgs(patch, originalConfig);
    return patch;
}

export function collectConfigDraftChanges({ scopeKeys = [], baselineValues = {}, draftValues = {} } = {}) {
    const changed = {};
    scopeKeys.forEach((key) => {
        const original = displayConfigValue(key, baselineValues);
        const current = draftValues[key];
        if (JSON.stringify(current ?? '') !== JSON.stringify(original ?? '')) changed[key] = current;
    });
    return changed;
}

function mergeNetworkArgs(patch, originalConfig) {
    const changedSpecs = [...NETWORK_ARG_FIELD_MAP.values()].filter((spec) => spec.key in patch);
    if (!changedSpecs.length) return;
    const replacements = new Map(changedSpecs.map((spec) => [spec.arg, formatNetworkArg(spec, patch[spec.key])]));
    const next = [];
    const seen = new Set();
    for (const raw of Array.isArray(originalConfig.network_args) ? originalConfig.network_args : []) {
        const parsed = parseNetworkArgEntry(raw);
        if (!parsed || !replacements.has(parsed.arg)) {
            next.push(raw);
            continue;
        }
        next.push(replacements.get(parsed.arg));
        seen.add(parsed.arg);
    }
    for (const [arg, value] of replacements) {
        if (!seen.has(arg)) next.push(value);
    }
    changedSpecs.forEach((spec) => { delete patch[spec.key]; });
    patch.network_args = next;
}

export function configValueForControl(value) {
    return Array.isArray(value) ? value.join('\n') : value;
}
