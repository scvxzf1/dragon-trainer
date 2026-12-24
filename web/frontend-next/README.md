# Dragon Next

React 工作台使用 `/next` 入口，复用 aiohttp API；访问服务根路径 `/` 默认跳转到 Next。历史 `/?ui=dragon` 和 `/?ui=classic` 地址会兼容重定向到 Next，不再加载旧 UI。
历史验收与阶段实施记录已归档至 [实施记录](../../_archive/docs/features/dragon-next-implementation.md) 与 [UI/UX 实施进度](../../_archive/docs/features/dragon-next-uiux-progress.md)。

## 开发

验证工具链为 Node 24.13.0、pnpm 11.9.0，运行依赖已锁定：

```bash
pnpm --dir web/frontend-next install --frozen-lockfile
DRAGON_API_TARGET=http://127.0.0.1:20102 pnpm --dir web/frontend-next dev
```

通过 Vite 输出的 URL 访问 `/next/training`。后端另行按仓库指南启动；上述命令不启动训练。
开发代理同时转发 `/api` 和 `/ws`。生产由 Python 服务托管静态文件，不需要 Node 常驻。

没有可用后端时，可启动合成数据只读预览（Node 24 和本机 Chrome）：

```bash
DRAGON_PREVIEW_PORT=20521 node web/frontend-next/scripts/preview-isolated.mjs
```

该入口只绑定 `127.0.0.1`，复用 E2E fixture，所有 API 写请求返回 403，没有真实后端代理。
监控是合成快照，WS 显示断开是预期；不能用它验收真实训练、保存或调度。

## 使用引导

首访时右下角会出现欢迎卡。按 `Esc` 或点「暂不需要」即可关闭。随时可在导航栏的指南针「使用引导」中重新开始，手机上先展开导航。

- **全局快速引导**从训练配置开始。用「步骤目录」直达任一步，在各页面步骤中也可点「深入本页」无缝切入该页详细引导；支持按 `←`、`→` 逐步浏览，按 `Esc` 或点「跳过」退出。需要指定数据集、子集或任务的子页在对应步骤中介绍，从实际记录进入后可继续使用本页引导。
- **本页详细引导**按当前视图定位，并按步骤高亮最相关的「关联界面」入口。点「关联界面」中的页面会从目标页第一步继续，勾选「仅前往该页」可结束引导并跳转。若有未保存修改，取消离页会保留草稿和当前步骤。字段说明仍从字段旁的 `?` 查看。
- 引导只导航、滚动和高亮。隐藏、折叠或尚未加载的区域会使用居中卡片，不会代用户展开面板、保存配置、入队或启动任务。进度保存在浏览器的 `dragon-next:onboarding:v1`，并在「使用引导」菜单中展示「已完成 · 可重播 / 已看过 · 可重播」状态（不含真实任务 ID 或数据集路径），两种引导均可随时重复触发。浏览器禁止存储时只在内存中记录。

### 路由与锚点

表中路径相对 `/next`。全局步骤按导航顺序排列，局部步骤按 `data-guide` 的值依次定位。组件路径相对 `src/features/`，同一目录下的组件省略重复前缀和 `.tsx` 后缀。

| 路由或视图 | 全局步骤与锚点 | 本页锚点 | 页面组件 |
| --- | --- | --- | --- |
| 工作台导航 | 1 `app-nav` | 由当前页面决定 | `src/app/Topbar.tsx` |
| `/training` | 2 `training-setup-header` | `training-library`、`training-setup-header`、`training-commands`、`training-stages`、`training-fields`、`training-launch` | `training-config/TrainingConfigLibrary`、`TrainingSetupHeader`、`TrainingCommands`、`TrainingEditor`、`TrainingEditorScrollArea` |
| `/datasets` | 3 `dataset-topbar` | `dataset-topbar`、`dataset-library`、`dataset-commands`、`dataset-defaults`、`dataset-images` | `dataset-editor/DatasetTopBar`、`DatasetWorkspace`、`DatasetPresetEditor`、`DatasetDefaultsEditor`、`SortableDatasetSubset` |
| `/datasets/workspace/preview` | 3 | `images-topbar`、`images-panel` | `dataset-editor/DatasetImageWorkspacePage` |
| `/datasets/workspace/masks`、`/datasets/masks` | 3 | 图片工作台先看 `images-topbar`，两者共用 `mask-toolbar`、`mask-workspace` | `mask-editor/MaskEditorPage` |
| `/datasets/workspace/tagging/*` | 3 | `images-topbar`、`caption-tabs`、下方打标各视图的内容区 | `dataset-editor/DatasetImageWorkspacePage`、`captioning/CaptioningPage` |
| `/data` | 4 `data-storage` | `data-roots`、`data-storage`、`data-retention` | `data-management/DataManagementPage` |
| `/queue` | 5 `queue-header` | `queue-header`、`queue-stats`、`queue-list`、`queue-policy` | `training-queue/QueuePage`、`QueuePolicyForm` |
| `/monitor`、`?preview=running` | 6 `monitor-header` | `monitor-header`、`monitor-connection`、`monitor-views` | `live-monitor/LiveMonitorPage`、`MonitorPreviewPage` |
| 监控中的最近训练详情 | 6 | `history-detail`、`history-views` | `live-monitor/MonitorHistoryWorkspace`、`training-history/HistoryDetailPage` |
| `/history` | 7 `history-header` | `history-header`、`history-filters`、`history-groups`、`history-list` | `training-history/HistoryPage` |
| `/history/aggregate` | 7 | `timeline-header`、`history-timeline` | `training-history/HistoryTimeline` |
| `/history/:taskId` | 7 | `history-views`、`history-detail` | `training-history/HistoryDetailPage` |
| `/preview` | 8 `preview-controls` | `preview-controls`、`preview-images`、`preview-weights` | `preview-workspace/PreviewWorkspace`、`PreviewAssets` |
| `/models` | 9 `models-header` | `models-library`、`models-paths`、`models-save` | `settings/ModelConfigPage` |
| `/captioning`、`?job=…` | 10 `caption-tabs` | `caption-tabs`、`caption-main`、`caption-jobs`，审阅时先看任务列表再看内容 | `captioning/CaptioningPage` |
| `/captioning/providers` | 10 | `caption-tabs`、`providers-header`、`caption-providers` | `captioning/CaptionProviders` |
| `/captioning/prompts` | 10 | `caption-tabs`、`prompts-header`、`caption-prompts` | `captioning/CaptionPrompts` |
| `/captioning/assets` | 10 | `caption-tabs`、`assets-header`、`caption-assets` | `captioning/CaptionAssets` |
| `/settings` | 11 `settings-nav` | `settings-nav`、`settings-scale`、`settings-save` | `settings/SettingsPage` |
| `/image-test` | 12 `image-status` | `image-parameters`、`image-status`、`image-output` | `image-test/ImageTestPage` |
| `/weight-analysis` | 13 `weight-source` | `weight-source`、`weight-results` | `weight-analysis/WeightAnalysisPage` |
| `/environment` | 14 `environment-header` | `environment-header`、`environment-summary` | `environment/EnvironmentPage` |

### 实现与验证

- `src/app/navigation.ts` 共用主导航与辅助工具列表。`src/app/router.tsx` 在工作台外层挂载 `OnboardingProvider`。`src/styles/base.css` 定义引导层级。
- `src/features/onboarding/` 下的 `context.ts`、`OnboardingProvider.tsx`、`useTourNavigation.ts` 管理会话和路由确认，`storage.ts` 维护进度。`GuideEntry.tsx`、`WelcomeCard.tsx`、`TourDialog.tsx` 和 `onboarding.css` 负责交互。`useGuidePosition.ts`、`placement.ts` 使用视口坐标定位，避免重复计算工作台缩放。
- 步骤定义在同目录的 `tours/types.ts`、`tours/global.ts`、`tours/local.ts`、`tours/workspaces.ts` 和 `tours/subpages.ts`。新增页面时同步补齐显式锚点和关联跳转。嵌入详情通过 `usePageGuide` 提供当前视图。
- `src/app/useTrainingContext.ts`、`training-config/` 下的 `useTrainingWorkspace.ts`、`useTrainingDevices.ts`、`useDistributedCard.ts`、`useTrainingHotstart.ts` 及 `captioning/CaptionSource.tsx`、`image-test/ImageTestPage.tsx` 在引导期间暂停自动回写或诊断请求。队列策略草稿复用 `useUnsavedChangesGuard`。
- `src/features/onboarding/onboarding.test.ts` 验证路由、存储和定位。`e2e/onboarding.spec.ts` 复用 `e2e/fixtures.ts`，在浏览器中检查跨页、取消离页、缩放、降级以及零写请求。

```bash
pnpm --dir web/frontend-next test src/features/onboarding
DRAGON_E2E_PORT=5184 pnpm --dir web/frontend-next test:e2e e2e/onboarding.spec.ts e2e/workspace.spec.ts e2e/scale-keyboard.spec.ts
```

## 验证与部署

按 [验证策略](../../AGENTS.md#验证策略) 选择所需入口。日常开发以差异审阅和必要的类型检查
收尾；低风险文案、样式和局部 UI 修改不默认新增测试或运行 E2E。

| 用途 | 命令 | 使用时机 |
| --- | --- | --- |
| 单独类型检查 | `pnpm --dir web/frontend-next typecheck` | 修改类型、组件接口或需要静态反馈时 |
| 类型检查与单元测试 | `python tasks.py web-next-check` | 相关逻辑需要验证或集中验收时；局部逻辑优先选择相关用例 |
| 浏览器验收 | `python tasks.py web-next-e2e` | 关键交互、明确发布要求或用户指定验证 |
| 部署构建 | `python tasks.py web-next-build` | 准备发布前端静态资源时 |

维护执行使用原生命令，Python 入口优先使用 `.venv/bin/python`。验收可以独立于开发推进，
必要的关键交互或发布条件须有对应证据；待验收范围要明确标注。
E2E 使用独立的 5174 端口和系统 Chrome，所有 API 与训练 WebSocket 均被 mock。
并发验证可通过 `DRAGON_E2E_PORT` 指定空闲端口，并给 Playwright 传入独立 `--output` 目录；不会复用或终止已有服务。
未安装 Chrome 时需先配置 Playwright 的浏览器通道，不能把测试改成对用户后端执行写操作。

构建在临时目录完成，先发布带哈希资源，最后原子替换 `web/static/dragon-next/index.html`。
旧入口副本为 `previous-index.html`，旧 chunks 保留；不会清空正在被访问的资源目录。
生产默认不发布 source map。新构建不依赖外部字体/CDN。
需要在发布前做隔离候选构建时，可设置 `DRAGON_NEXT_DESTINATION=/tmp/dragon-next-candidate`
覆盖发布目标；未设置时仍使用 `web/static/dragon-next`，默认行为不变。
候选包可用 `DRAGON_S5_CANDIDATE=/tmp/dragon-next-candidate node web/frontend-next/scripts/verify-release-candidate.mjs`
核对入口引用的哈希资源、旧 chunk 保留、`previous-index.html`、原子替换和临时根回退。

发布后访问 Python 服务的 `/next/training`，检查 `/next/history` 等深链刷新。
也可显式指定本机后端运行只读浏览器检查，命令不启动服务且会拦截非只读 API 请求：

```bash
DRAGON_VERIFY_URL=http://127.0.0.1:20102 node web/frontend-next/scripts/verify-production.mjs
```

检查八页、旧入口、页面错误、溢出与首路由 JS gzip 体积。报告和截图默认写入
`/tmp/dragon-next-production-check`，可用 `DRAGON_VERIFY_OUTPUT` 指定其他目录。
生产截图可能包含用户信息，不应提交或发送到外部评审服务。

故障时使用 Next 错误页中的“训练配置”恢复入口；`previous-index.html` 与旧 hashed chunks 仅用于发布回退，不是可选的旧 UI 入口。
`web/static/dragon-next/previous-index.html` 保留上一次构建的入口文件。
需要回退静态版本时，先备份当前 `index.html`，将 `previous-index.html` 复制到同目录临时文件，
再原子替换 `index.html`。这只回退前端，不回滚业务数据；不要直接打开副本的静态 URL，router 仍要求 `/next`。

## 维护边界

- 共享表单控件默认样式位于 `src/styles/controlDefaults.css`，通过 `control-defaults` cascade layer 加载，优先级低于 Tailwind utilities 和 feature/component 样式。普通按钮以内容和 padding 确定高度；不要恢复全局 `button` 最小高度或悬停位移。开关、帮助图标、拖拽柄和图片按钮由组件控制几何，移动端普通按钮与通用图标按钮仍保留较大的点击区域。checkbox/radio/range 等原生控件不套用文本框装饰。

- 训练字段帮助采用“简短说明 + 建议”及可选的选项、注意和折叠进阶。正文分成七册，旧七段说明、builder 和转换适配器已移除，完整帮助在打开弹窗时按需加载。编辑正文后，从仓库根目录运行 `node web/frontend-next/scripts/generate-field-help-summary.mjs` 生成轻量摘要，加 `--check` 检查同步。分册职责、事实来源和新增方式见 [帮助维护说明](src/features/training-config/domain/help/README.md)。在分组、积木流和显存优化视图中，点击帮助里的可用相关参数可展开目标分组并聚焦字段。预检结果只为能定位的检查项提供按钮，数据集路径与分桶问题指向「数据集配置」，预览文本缓存问题指向「使用文本缓存」。

- 历史任务的样张弹窗采用大尺寸布局：桌面左侧查看图片、右侧查看参数、下载与原始元数据；图片区支持滚轮和按钮缩放、拖动平移、适应窗口及重置为 100%。切换样张会重置视图，窄屏改为上下排列。

- 当前监控页右上角的“最近训练”可展开最近 20 条历史任务，点击任务在原页面查看概览、指标、产物、日志和配置。“返回当前监控”保留监控滚动位置和图表设置；关闭侧栏也会返回监控，查看历史期间实时监控继续刷新。

- 训练队列在确认取消、停止或移出单条记录时重新读取任务状态。状态变化后需重新选择操作。自动重试次数包含首次运行，等待时间可填小数秒。

- 当前监控页区分“无任务、身份未确认、断线/状态待确认、运行中、已结束”五类状态：状态刷新失败时保留上次读取的快照并禁用停止操作。任务身份必须经 HTTP 快照确认后才读取该任务的曲线/日志/样张，数据请求都带 task_id 防串；迟到的旧任务响应会被丢弃，切换到新任务时旧显示被清理。任务结束（最终 status 广播 + HTTP 快照确认）后保留本次曲线、样张与日志为只读展示，结果标签来自结束消息或 history meta 的真实 state（完成/停止/失败/中断），不能从 idle、断线或最终同步失败推断成功；结束原因无法解析时显示“结果待确认”。已结束任务的持续数据刷新与停止操作关闭，仅保留历史/配置入口，并在出现下一个活动任务时自动切换监控目标。

- 数据集蓝图页采用与训练配置页一致的单行紧凑顶栏（汇总计数胶囊 + 目标训练配置/硬件预设选择 + 步数徽标 + 步数估算 + 预设库收折按钮），右侧编辑区顶部固定粘性预设标题与分组操作栏（主操作“保存/新建/另存”、次级管理组与右侧“应用到当前训练配置”）；“默认训练参数”支持带摘要胶囊的折叠切换与 2×2 分区卡片排布，子集卡片将原始图片目录与基础采样规则前置、派生/缓存目录弱化归组，并在“高级规则”标题实时回显蒙版、实验规则与子集参数覆写徽章，“实验规则”拆分为开关置顶的独立规则子卡片。每个已保存子集通过头部「图片工作台」进入 `/next/datasets/workspace/{preview|masks|tagging}`：外层采用单行紧凑工作台顶栏（返回按钮 + 预设/子集面包屑 + 分段功能切换），三个视图共享预设/子集/`model_family` 上下文，显式返回与浏览器后退恢复数据集列表滚动位置；预览视图采用顶部元数据胶囊条、页内文件名/标注快速筛选、WebP 缩略图优先加载（自动回退原图）及大图查看器缩略图垫底 + 前后张原图预取与方向键切图；手绘蒙版视图默认在桌面端展开 `128×128` 紧凑图片列表、为右侧绘制/历史/预览/缩放工具分组标注文字，后端支持 `?binary=1` 零像素解码元数据读取与 `/base`、`/raw` 强缓存二进制流（无蒙版时前端直接填充全白画布），前端结合有界解码缓存、同子集无黑屏过渡与相邻图片预取，支持工具栏按钮与键盘 `↑ / ↓ / ← / →` 方向键快速切换上下张图片（含跨页衔接与未保存离开保护）；内嵌打标视图收敛重复标题与空白任务栏，带入对应数据集和子集，同时保留打标任务、结果审阅及接入/提示词/本地资源配置入口；旧 `/next/datasets/masks` 路由需显式携带 `model_family`。详见 [手动蒙版编辑器](../../docs/features/manual-mask-editor.md) 与 [打标工作台](../../docs/features/tagging-workbench.md)。

- 训练页通过“选择与配置数据集”打开独立弹窗，支持蓝图库搜索、多子集原始图片数量、缩略图与展开预览、目录和重复次数编辑、正则化标记及添加/移除子集。数量来自已保存蓝图的原始图片目录，不等同于训练实际样本量；选择弹窗为每个子集预览前 8 张。数据集蓝图的图片工作台每页显示 24 张，没有 120 张的总量上限，单次 API 请求最多返回 120 张。修改共享蓝图参数须确认保存，影响所有引用该蓝图的配置；“使用此数据集”只更新训练草稿，仍需保存训练配置。关闭或切换时保护未保存参数。阶段调度蓝图的子集结构及更多高级参数在“完整蓝图管理”中编辑。

- 数据集蓝图的每个子集在“高级规则 → 蒙版”中配置 `mask_mode` 和 `mask_dir`，普通与正则化子集可独立设置。外部模式要求目录非空，图片 `001.jpg` 对应 `001_mask.png`；白色参与损失，黑色忽略，缺失文件回退整图。整图训练请显式选择“不使用蒙版”，不要依赖关闭全局 `masked_loss`。切换为其他模式保存时会清除外部目录，并同步旧 `alpha_mask` 字段，避免残留配置改变模式。

- 数据集蓝图字段帮助显示配置路径（如 `nl_tag_mix.tag_ratio` 和 `stage_schedule[].start_pct`），覆盖默认参数、子集路径与角色、蒙版、实验规则及阶段调度。问号展开简短说明与高亮建议，枚举提供选项表，进阶默认折叠；只读蓝图也可查看。帮助按钮与表单标签独立，按 Escape 先关闭字段帮助并返回按钮焦点。字段语义与适用范围见 [数据集编辑器](../../docs/features/dataset-editor.md#字段帮助与常用规则)。

- 在训练页阶段导航栏点击「显存优化」（或在「视图与说明设置」中切换）进入显存优化工作台：顶部以五段式“当前显存链路”展示底模量化、激活重算、块交换、编译加速与有效批量的实时状态与模型块上限，并提供离线基座量化工具入口；检测到冲突时提供一键修正与可撤回回退；组合方案区支持悬停/聚焦实时预览改动字段差值，涵盖完整重算、重算+块交换、常驻优先、Block INT8（Jetfire）与离线量化权重适配。参数区复用父子内嵌面板与低频抽屉，按“核心显存调优”与默认折叠的“扩展与工程调优”两级组织，并在组内展示跨参数联动与互斥跳转提示；点击链路节点、关联提示或帮助中的相关参数会自动展开对应分组/抽屉并高亮定位。从基座量化页点击「显存优化配置」可直接进入此视图，保留浏览器原有布局偏好。离线预设适用于普通 LoRA，需先选择对应的离线底模。两种量化预设会关闭冲突的自适应精度和 OOM 自动重试。组合方案与一键修正仅写入当前草稿，保存或更换配置前可撤回最近一次操作并保留后续手动修改；最终兼容性以训练预检为准。
- 工作台切换到 Block INT8（Jetfire）或应用 Jetfire 显存预设时通常自动开启融合非线性（`jetfire_fused_nonlinear`）。Anima 和 Z-Image 在未编译且已启用 DiT 归一化融合时保留原选择（默认关闭），详见 [Jetfire 训练说明](../../docs/experimental/jetfire-triton-m23.md)。在支持的模型族或前反向模式之间切换会保留选择。打开已有配置沿用保存值，撤销底模计算路径修改时一并恢复联动的开关。

- 训练配置操作栏提供“分组视图 / 积木流视图 / 显存优化”，首次默认分组，浏览器记住布局选择。积木流连续显示四个阶段；两种视图共用 12 列响应式对齐网格（窄屏单列、中宽双列、宽屏三至四列，长文本/路径占双倍列宽，末尾孤儿项保持列宽不拉满整行）。常规“当前适用”视图按模型族隔离无关专属项，并将条件未满足的从属参数与保持默认的低频工程项收敛至各分组底部的“按需与高级选项”折叠抽屉；父开关激活时，关联子参数紧贴父项下方以内嵌面板展开；未保存改动或遗留冲突值始终自动浮出。单字段常驻核心组采用去嵌套扁平标题。布尔开关在标题栏，顶部“视图与说明设置”可切换完全隐藏、单行显示或完整显示，默认单行并固定单行占位；仅与已知继承值不同的字段显示覆写状态，并提供恢复继承值和撤销未保存修改两个独立操作。阶段栏点击滚动定位，手动滚动同步高亮；切换保留草稿、搜索、筛选、折叠和预检结果，不自动保存。详见 [配置工作台](../../docs/features/config-workbench.md#next-react-配置工作台)。

- 训练配置页顶部合并为两行紧凑工作栏：首行集中展示训练配置选择（区分“我的配置”与“官方模板”分组）、带中文说明的硬件预设、可点击的训练步数估算徽章及同步/未保存状态标签；第二行操作栏左侧保留配置库收折、保存菜单、预览变更、采样、TOML 与“变更与预检”，右侧集中放置预检、深灰入队与蓝色立即启动按钮（移除重复“更多”菜单与重复估算图标）。编辑区顶部将四阶段导航标签、参数搜索、参数视图筛选及“分组 / 积木流 / 显存优化”与说明密度菜单合并为单行工具栏；模型组合快选与“模型库”入口内嵌至“输入准备 → 模型与编码器”分组头部。DiT、Qwen3 和 VAE 的文件夹按钮（含训练配置与模型库页）通过只读 `GET /api/settings/model-files` 浏览服务器任意可读模型文件或 Diffusers 目录并仅修改草稿；打开弹窗时自动定位到已填路径所在目录，支持可编辑地址栏跳转、面包屑导航以及拖入文件自动补全路径（纯文件名拖入时通过 `POST /api/settings/model-files/locate` 在常用及相邻目录树中按文件名与大小匹配）；旧后端继续支持手动填写路径。需要重新加载后端才能启用新增定位接口与目录范围扩展。

- 桌面训练配置页固定在视口内，参数区使用独立自定义滚动条，支持滚轮、滑块拖拽、轨道点击和方向键、Page Up/Down、Home/End；配置库列表独立滚动，按“我的配置 / 官方模板”双标签页分流管理，单行紧凑展示配置项并提供一键“派生 / 复制配置”另存为可编辑副本（仅重名或搜索时展开完整路径）。配置库标题区可选择自动、侧边或顶部排列（自动模式在工作区宽度 ≤ 780px 时切换为上下布局），排列方式、展开状态和两种排列的拖拽尺寸保存在当前浏览器；手机端始终上下排列并由页面滚动。训练量估算、变更预览和预检结果通过弹窗访问。

- 训练配置的“文本编码上限（token）”和“MOSS 文本编码器精度”仅在当前草稿模型族为 MOSS-Image 时渲染（包括全部参数、已修改和搜索视图）；切换模型族不清除草稿值。两个选项复用普通数字/枚举卡片样式；卡片外框仅在键盘聚焦时高亮，鼠标点击不保留蓝色外框。

- 训练设备在“设备与性能”中选择；设备读取失败、已选设备失效或并行模式不可用时，操作栏下方直接显示禁用原因，并提供“检查训练设备”弹窗入口。单卡使用逐卡单选，多卡数据并行需要显式切换模式并选择至少两张卡；选择仅记在当前浏览器，不写入训练 TOML。已选设备消失或型号变化时阻止提交，需重新选卡。普通预检、启动确认和入队共用同一 GPU 白名单，确认弹窗只显示摘要。后端既有 Accelerate 环境变量覆盖规则仍然适用。
- 启动和入队的确认弹窗会标出新 NF4 权重的编译风险。检查结果全部可确认时，可额外勾选「我已了解以上风险，仍要继续」，再点击「无视风险继续启动」或「无视风险继续入队」。确认仅用于本次请求或该队列项；配置、设备或检查报告改变后需重新确认。缺失文件、损坏格式及其他不兼容配置仍会阻止启动。规则和命令行入口见 [训练预检与风险确认](../../docs/features/config-workbench.md#训练预检与风险确认)。
- “设备与性能”顶部通过统一的“训练设备与并行”内联面板集中承载单卡、多卡数据并行和流水线并行切换及物理 GPU 选卡，下方分组集中展示精度、显存管理、编译和诊断设置；预处理与数据加载移到“输入准备”。Anima、MOSS-Image 和 Krea-2 已接入实验 PP 训练会话，其余模型族仍具名拒绝。切至流水线并行时内联展开阶段数、微批数量及“PP 块交换”（`pipeline_parallel_blocks_to_swap`，仅 Krea-2 可设非零；普通 `blocks_to_swap` 必须为 0）。卡片显示当前配置/草稿值，编辑时更新草稿并保存本机 `[distributed]` 缺省值；保存训练配置后刷新、预检和启动使用相同值。手机端配置页整体滚动，避免设备栏挤压参数编辑区域。
- Krea-2 微批数量必须整除训练 batch，且不少于两阶段；预检会给出可执行的修正建议，不自动夹紧。交换值为 0 时保留 `KREA2_PP_SWAP_BLOCKS` 环境变量回退，未设置该变量才关闭交换。冻结 runtime 直训只有在 VAE/text 缓存逐图有效、latent identity 可接受且无采样/CMMD 时，才允许跳过缺失但不会加载的 VAE；普通配置仍先预处理并要求 VAE 文件存在。现场验收范围见 [PP WebUI 验收记录](../../docs/findings/krea2_pp_webui_acceptance_20261117.md)。
- 交换块数字段根据当前草稿的基础模型路径读取实际 block 总数及交换上限，在“?”帮助弹窗的“实际模型结构”中显示检测结果及“刷新”，同时设置输入上限。帮助关闭时仍保留检测和输入校验；只读 safetensors header，不加载模型或占用 GPU。输入在失焦或 Enter 时确认；超过已读取上限时恢复修改前数值并弹窗提示，不自动保存。修改模型路径或模型族后自动更新，“刷新”检查权重文件变化；读取中或失败时不沿用旧上限，不改写既有交换值。支持单文件、单权重本地目录及带 safetensors 分片索引的目录；需后端提供 `/api/config/model-blocks`。
- 训练量估算显示已保存配置的样本构成、有效批量和步数。分桶面板通过 `GET /api/config/steps?include_buckets=1` 优先读取 `image_dir` 图片头，按已保存数据集分桶设置计算目标桶尺寸与数量；训练目录为空时读取源图并应用最低像素过滤。两条路径均复用预处理选桶逻辑（含 Qwen-Image 2.1 的 32 像素对齐和不放大规则），不生成预处理文件。面板区分训练目录目标桶和源图预测，并兼容旧后端的目录尺寸实测，支持数据集筛选、数量/宽高比排序。该分布不包含重复、抽样、验证划分和克隆，不等同于运行时 dataloader 分桶。每个子集最多扫描 20,000 张、10 秒（在图片之间检查），部分结果会显示未读/未统计数量。图片头缓存按路径、修改时间和大小失效，重新估算可刷新目录统计。弹窗与分桶列表独立滚动并隔离滚动边界，弹窗打开期间锁定页面滚动，关闭后恢复。此功能需要更新后端，旧后端会显示分桶不可用提示。

- `app/` 管理壳、路由和 UI 偏好；`features/` 按领域管理表单、API、状态和样式。
- 辅助工具的生图测试、权重分析和环境检测由 Next 独立页面实现，复用现有 HTTP API，不依赖旧界面 DOM 或状态。
- 旧字段目录与能力规则只按纯模块复用，不挂载旧 DOM 或全局业务状态。
- 配置、样张提示词、候选标注、模型库均保留独立草稿；保存不自动执行训练。
- 所有 mutation 禁用自动重试；连接中断按结果未知提示，必须核对服务器后再重试。
- 模型库沿用 revision 冲突控制。普通配置/TXT 的跨标签原子版本保护仍受后端接口能力限制。

- 样张提示词的图像编辑样张在列表与编辑表单中显示全部参考图缩略图；点击或键盘激活可展开大图，关闭按钮、Escape 或点击遮罩返回原草稿。展开时先复用已显示的缩略图，再异步解码最长边不超过 1600 像素的高质量 JPEG 预览；预览保持 `private, no-store`，不新增缓存，也不改变训练原图。旧服务器图片绝对路径与导入参考图均支持只读预览，不会因预览导入图片或改写样张路径。此功能需要后端的 `/api/config/sample-references/preview` 接口；显示尺寸优化需要后端支持 `display=1`。

- 历史 GPU 图表从只读 `/api/training/history/{task_id}/system` 分页读取采样，显示进度，可取消/重新读取；切换任务会取消旧请求。三个图表分别选择 `0–2000`、`2000–4000` 等半开采样区间（原生下拉菜单可滚动），末段按总数标记；“全部已读取”随读取长度自动抽取首尾和桶内极值，平滑先于抽样，缺失设备记录保持断档。取消或失败后明确保留已读取范围，不宣称全量。普通详情仍只返回最近 1000 条系统记录；该分页功能需更新后端，旧进程需在训练安全时重新加载。

- 实时监控和历史详情将 Loss、学习率合为一张双轴图（蓝色 Loss 左轴、橙色学习率右轴），共享窗口、平滑、鼠标与键盘查阅；两条曲线及其数值仍可独立显隐，CMMD 保持独立。共同抽样索引同时保留两边峰谷与独立断档。合并图支持每 2000 个训练采样点的半开区间与可滚动原生下拉；区间按点数划分，横轴仍保留真实 STEP（无 STEP 时为原始采样序号）。显式非训练事件不计入区间，缺失指标断档；“全部已读取”先平滑后自适应抽样，保留首尾、峰谷和断档，分别显示有效、渲染与已读取点数。源记录总数包含非训练事件时另行标注，不据此虚构未读取训练区间。
  实时页面通过 `/api/training/metrics?all=1&task_id=...` 读取当前任务已记录指标；未带 `all=1` 的旧调用仍只返回最近 500 条。此扩展需更新后端，旧进程须在训练安全时重新加载；旧后端仍只显示已返回的最近记录。

- 打标任务审阅新增跨页标签频次、筛选和批量草稿操作，应用前显示差异；保存全部草稿使用带 expected_caption 的原子内存候选 PATCH，不写 TXT。外部自然语言接入需显式确认标签拆分，冲突/结果未知先核对且保留草稿。范围与兼容边界见 [打标工作台](../../docs/features/tagging-workbench.md)。
