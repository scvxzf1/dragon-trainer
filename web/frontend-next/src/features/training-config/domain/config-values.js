import { FORM_UI_DEFAULTS, NETWORK_ARG_FIELD_MAP } from './defaults.js';
import { coerceNetworkArgValue, formatNetworkArg, parseNetworkArgEntry } from './network-args.js';
import { loraAdapterFlagsForKind, loraAdapterKindFromConfig, precisionPreferenceFromConfig, precisionPreferencePatch } from './config-value-helpers.js';
import { isBooleanConfigField, normalizeBooleanConfigValue } from './config-field-types.js';
import { isJetfireBaseCompute } from './model-family.js';

function networkArgMap(config) {
    const entries = Array.isArray(config?.network_args) ? config.network_args : [];
    return new Map(entries.map(parseNetworkArgEntry).filter(Boolean).map((item) => [item.arg, item.value]));
}

export function displayConfigValue(key, config) {
    if (key === 'caption_tag_dropout_rate' && ['moss', 'moss_image', 'moss-image'].includes(config?.model_family)
        && !normalizeBooleanConfigValue('use_shuffled_caption_variants', config?.use_shuffled_caption_variants)) {
        return config[key] ?? 0;
    }
    if (key === 'sample_vae_decode') return config?.sample_vae_decode ?? config?.qwen_sample_vae_decode ?? FORM_UI_DEFAULTS.sample_vae_decode;
    if (key === 'lora_adapter_kind') return loraAdapterKindFromConfig(config);
    if (key === 'precision_preference') return precisionPreferenceFromConfig(config);
    if (key === 'base_compute' && isJetfireBaseCompute(config?.base_compute)) return 'w8a8_jetfire';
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
