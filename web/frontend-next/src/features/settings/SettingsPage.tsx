import { findShortcutConflicts, syncShortcutsFromSettings } from "../../app/shortcuts";
import { ShortcutSettingsSection } from "./ShortcutSettingsSection";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderOpen, Save, RotateCcw } from "lucide-react";
import { useMemo, useState } from "react";
import { useServerDraft } from "../../components/useServerDraft";
import { useAppDialog } from "../../components/app-dialog/AppDialogContext";
import { ApiError } from "../../api/client";
import { QueryFeedback } from "../../components/QueryFeedback";
import { useTrainingContextStore } from "../../app/trainingContextStore";
import { resetHistorySelection } from "../training-history/historyNavigation";
import { fetchGlobalSettings, saveGlobalSettings, settingsKeys } from "./api";
import {
  SETTINGS_GROUPS,
  settingsDraft,
  settingsPatch,
  applySettingsDefaults,
} from "./settingsForm";
import { useSettingsSectionSpy } from "./useSettingsSectionSpy";
import "./settings.css";
import "./GlobalSettingsLayout.css";
import { SettingSwitch } from "../../components/SettingSwitch";
import { SettingsDirectoryDialog } from "./SettingsDirectoryDialog";

const navigationGroups = [...SETTINGS_GROUPS, { title: "快捷键", description: "按页面配置键盘操作" }];

export function SettingsPage() {
  const { confirm } = useAppDialog();
  const qc = useQueryClient();
  const query = useQuery({
    queryKey: settingsKeys.global,
    queryFn: ({ signal }) => fetchGlobalSettings(signal),
    retry: false,
  });
  const incoming = useMemo(
    () => (query.data ? settingsDraft(query.data) : undefined),
    [query.data],
  );
  const editor = useServerDraft(incoming);
  const { scrollContainerRef, activeIndex, jumpToSection } = useSettingsSectionSpy(editor.draft ? navigationGroups.length : 0);
  const shortcutConflict = Object.keys(findShortcutConflicts(editor.draft?.ui_shortcuts ?? {})).length > 0;
  const [notice, setNotice] = useState("");
  const [directoryField, setDirectoryField] = useState<string | null>(null);
  const save = useMutation({
    mutationFn: ({ payload }: { submitted: NonNullable<typeof editor.draft>; payload: Record<string, unknown> }) =>
      saveGlobalSettings(payload),
    onSuccess: async (data, { submitted, payload }) => {
      qc.setQueryData(settingsKeys.global, data);
      syncShortcutsFromSettings(data.ui_shortcuts);
      editor.accept(settingsDraft(data), submitted);
      if (data.requires_reload || "history_root" in payload) {
        resetHistorySelection();
        qc.removeQueries({ queryKey: ["training-history"] });
      }
      if (data.requires_reload) {
        await qc.cancelQueries({
          predicate: (q) => q.queryKey[0] !== "settings",
        });
        qc.removeQueries({ predicate: (q) => q.queryKey[0] !== "settings" });
        useTrainingContextStore.getState().selectConfigFile("");
      }
      setNotice(
        data.requires_reload
          ? "配置根已切换，现有文件未迁移。请刷新页面载入新目录。"
          : "全局设置已保存",
      );
      await qc.invalidateQueries({
        predicate: (q) => q.queryKey[0] !== "settings",
      });
      await qc.invalidateQueries({ queryKey: settingsKeys.models });
    },
    retry: false,
  });
  const saveConflict = save.error instanceof ApiError && save.error.status === 409;
  async function reloadAfterConflict() {
    if (!(await confirm({
      title: "重新读取设置？",
      message: "重新读取会放弃当前未保存的设置修改。是否继续？",
      confirmLabel: "放弃并重新读取",
      danger: true,
    }))) return;
    const refreshed = await query.refetch();
    if (!refreshed.isSuccess || refreshed.error || !refreshed.data) return;
    editor.replace(settingsDraft(refreshed.data));
    save.reset();
  }
  async function submit() {
    if (!editor.draft || !editor.baseline || save.isPending || saveConflict || shortcutConflict || query.error) return;
    const patch = settingsPatch(editor.draft, editor.baseline);
    const pathsChanged = [
      "configs_root",
      "history_root",
      "queue_root",
      "output_root",
      "image_test_save_root",
    ].some((key) => key in patch);
    if (
      pathsChanged &&
      !(await confirm({
        title: "确认更改目录设置？",
        message: "更改目录会切换后续读写范围，不迁移现有配置、队列或产物。确认保存吗？",
        confirmLabel: "确认保存",
      }))
    )
      return;
    save.mutate({
      submitted: editor.draft,
      payload: { ...patch, revision: editor.baseline.revision },
    });
  }
  return (
    <div className="settings-shell">
      <main className="settings-page global-settings-page">
        <header className="page-heading">
          <div>
            <p className="eyebrow">SYSTEM</p>
            <h1>全局设置</h1>
          </div>
          <span className="state-label">
            {editor.dirty ? "未保存" : query.error ? "读取失败" : !query.data ? "读取中" : "已同步"}
          </span>
        </header>
        <QueryFeedback query={query} label="设置" hasData={Boolean(query.data)} />
        {editor.draft ? (
          <div className="settings-layout">
            <nav className="settings-navigation" data-guide="settings-nav" aria-label="设置分组">
              <div className="settings-navigation-intro">
                <span>偏好设置</span>
                <p>管理文件位置、界面行为与页面缩放。</p>
              </div>
              <div className="settings-navigation-links">
                {navigationGroups.map((group, index) => (
                  <a
                    className="settings-navigation-link"
                    href={`#settings-group-${index}`}
                    key={group.title}
                    title={group.description}
                    data-active={activeIndex === index || undefined}
                    aria-current={activeIndex === index ? "location" : undefined}
                    onClick={(event) => jumpToSection(event, index)}
                  >
                    <strong>{group.title}</strong>
                  </a>
                ))}
              </div>
            </nav>
            <div className="settings-editor">
              <form
                className="settings-editor-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  submit();
                }}
              >
                <div className="settings-editor-scroll" ref={scrollContainerRef} role="region" aria-label="设置内容" tabIndex={0}>
                  <fieldset disabled={save.isPending} className="unframed-fieldset">
                    {SETTINGS_GROUPS.map((group, groupIndex) => (
                      <section
                        className="settings-section settings-group-card"
                        id={`settings-group-${groupIndex}`}
                        key={group.title}
                      >
                        <header className="settings-group-heading">
                          <h2>{group.title}</h2>
                          <p>{group.description}</p>
                        </header>
                        <div
                          className={`settings-grid settings-fields${group.title === "分页面缩放" ? " settings-scale-grid" : ""}`}
                        >
                          {group.fields.map((field) => (
                            <label
                              key={field.key}
                              className={`settings-field${field.kind === "boolean" ? " settings-field-switch" : ""}${field.kind === "text" ? " settings-field-path" : ""}`}
                            >
                              <span className="settings-field-label">{field.label}</span>
                              <small className="settings-field-description">
                                {field.description}
                              </small>
                              {field.kind === "boolean" ? (
                                <SettingSwitch
                                  aria-label={field.label}
                                  checked={Boolean(editor.draft![field.key])}
                                  onCheckedChange={(checked) =>
                                    editor.setDraft((d) => ({
                                      ...d!,
                                      [field.key]: checked,
                                    }))
                                  }
                                />
                              ) : field.kind === "text" ? (
                                <span className="settings-path-input">
                                  <input
                                    type="text"
                                    aria-label={field.label}
                                    placeholder={
                                      query.data?.effective_paths?.[field.key] ||
                                      "输入服务端目录路径"
                                    }
                                    value={String(editor.draft![field.key])}
                                    onChange={(e) =>
                                      editor.setDraft((d) => ({
                                        ...d!,
                                        [field.key]: e.target.value,
                                      }))
                                    }
                                  />
                                  <button
                                    type="button"
                                    className="settings-path-folder"
                                    title="浏览服务器目录"
                                    aria-label={`打开${field.label}`}
                                    onClick={(event) => {
                                      event.preventDefault();
                                      event.stopPropagation();
                                      setDirectoryField(field.key);
                                    }}
                                  >
                                    <FolderOpen size={16} aria-hidden="true" />
                                  </button>
                                </span>
                              ) : field.key === "ui_scale" ? (
                                <div className="settings-scale-control" data-guide="settings-scale">
                                  <div className="settings-scale-presets" aria-label="缩放预设">
                                    {[80, 90, 100, 110, 125].map((preset) => (
                                      <button
                                        type="button"
                                        key={preset}
                                        className={Number(editor.draft![field.key]) === preset ? "is-active" : undefined}
                                        onClick={() =>
                                          editor.setDraft((d) => ({ ...d!, [field.key]: preset }))
                                        }
                                      >
                                        {preset}%
                                      </button>
                                    ))}
                                  </div>
                                  <div className="settings-scale-input">
                                    <input
                                      type="range"
                                      min={field.min}
                                      max={field.max}
                                      value={Number(editor.draft![field.key]) || 100}
                                      aria-label="全局缩放滑块"
                                      onChange={(e) =>
                                        editor.setDraft((d) => ({ ...d!, [field.key]: Number(e.target.value) }))
                                      }
                                    />
                                    <input
                                      type="number"
                                      min={field.min}
                                      max={field.max}
                                      required
                                      aria-label={field.label}
                                      value={String(editor.draft![field.key])}
                                      onChange={(e) =>
                                        editor.setDraft((d) => ({
                                          ...d!,
                                          [field.key]: e.target.value !== "" ? Number(e.target.value) : e.target.value,
                                        }))
                                      }
                                    />
                                  </div>
                                </div>
                              ) : (
                                <input
                                  type={field.kind}
                                  min={field.min}
                                  max={field.max}
                                  required={!field.optional}
                                  placeholder={field.optional ? "跟随全局" : ""}
                                  value={String(editor.draft![field.key])}
                                  onChange={(e) =>
                                    editor.setDraft((d) => ({
                                      ...d!,
                                      [field.key]:
                                        e.target.value !== ""
                                          ? Number(e.target.value)
                                          : e.target.value,
                                    }))
                                  }
                                />
                              )}
                              {field.kind === "text" &&
                                query.data?.effective_paths?.[field.key] && (
                                  <small className="effective-path settings-effective-path">
                                    <span>实际生效</span>
                                    <code>{query.data.effective_paths[field.key]}</code>
                                  </small>
                                )}
                            </label>
                          ))}
                        </div>
                      </section>
                    ))}
                    <ShortcutSettingsSection id={`settings-group-${SETTINGS_GROUPS.length}`} value={editor.draft.ui_shortcuts}
                      onChange={ui_shortcuts => editor.setDraft(current => ({ ...current!, ui_shortcuts }))} />
                  </fieldset>
                </div>
                <footer className="settings-actions" data-guide="settings-save">
                  <button
                    type="submit"
                    className="primary-command"
                    disabled={!editor.dirty || save.isPending || saveConflict || shortcutConflict || Boolean(query.error)}
                  >
                    <Save size={16} />
                    {save.isPending ? "保存中" : "保存设置"}
                  </button>
                  <button
                    type="button"
                    disabled={!editor.dirty || save.isPending}
                    onClick={editor.reset}
                  >
                    <RotateCcw size={16} />
                    还原修改
                  </button>
                  <button
                    type="button"
                    disabled={save.isPending || !query.data?.defaults}
                    onClick={() => {
                      void confirm({
                        title: "恢复默认设置？",
                        message: "将当前表单恢复为服务器提供的默认值？保存后才会生效。",
                        confirmLabel: "恢复默认",
                      }).then((ok) => {
                        if (ok)
                          editor.setDraft(
                            applySettingsDefaults(
                              editor.draft!,
                              query.data?.defaults,
                            ),
                          );
                      });
                    }}
                  >
                    恢复默认
                  </button>
                  <div className="settings-actions-feedback">
                    {save.error && (
                      <p role="alert" className="form-error">
                        {save.error.message}
                        {saveConflict && <button type="button" onClick={() => void reloadAfterConflict()}>重新读取设置</button>}
                      </p>
                    )}
                    {notice && !editor.dirty && !query.error && <p role="status">{notice}</p>}
                  </div>
                </footer>
              </form>
            </div>
          </div>
        ) : null}
      </main>
      {directoryField && (
        <SettingsDirectoryDialog
          label={SETTINGS_GROUPS.flatMap((group) => group.fields).find((field) => field.key === directoryField)?.label ?? "目录"}
          disabled={save.isPending}
          onClose={() => setDirectoryField(null)}
          onSelect={(path) => {
            editor.setDraft((draft) => ({ ...draft!, [directoryField]: path }));
            setDirectoryField(null);
          }}
        />
      )}
    </div>
  );
}
