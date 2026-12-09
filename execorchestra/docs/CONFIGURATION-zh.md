# 中文配置参考

本文覆盖 [config.example.json](../sgar_mvp/config.example.json) 中的字段，主要说明 `scripts/run.sh` 启动的正式执行流程。表中的「模板值」是初始化写入的值，「缺省行为」是省略字段后程序的行为。两者可能不同。

## 配置文件与优先级

在 `ExecOrchestra/execorchestra` 下运行 `python -m scripts.prepare_release init`，会在首次初始化时将模板复制为 `sgar_mvp/config.json`。后续编辑本地的 `config.json`。配置文件使用标准 JSON，字段说明在本文查阅。 [初始化实现](../scripts/prepare_release.py#L46-L54)

- API 密钥和服务地址通常放在项目根目录的 `.env`。同名变量优先读取当前进程环境，其次读取 `.env`。`LLM_API_KEY` 覆盖 JSON 中的 `llm_key`，`LLM_BASE_URL` 覆盖 `llm_settings.base_url`。`OPENAI_BASE_URL` 是 Base URL 的备用变量名。 [配置读取](../sgar_mvp/main.py#L672-L740)
- `scripts/run.sh` 默认使用 `sgar_mvp/config.json`，也可以通过 `SGAR_CONFIG` 指定。直接使用 CLI 时，`--config` 的相对路径以 `sgar_mvp/` 为基准。运行设置中的相对路径以 `execorchestra/` 项目目录为基准。 [启动脚本](../scripts/run.sh) · [CLI 参数](../sgar_mvp/main.py#L793-L809) · [运行设置](../sgar_mvp/src/runtime_bootstrap.py#L74-L104)
- 向量服务的地址、模型 ID 和分词器路径配置在 `sgar_mvp/config/embedding_release.json`，密钥使用 `.env` 中的 `SGAR_EMBEDDING_API_KEY`。代理和工具服务也有各自的环境变量。 [模型与服务](SERVICES.md)

## 顶层字段

| 字段 | 类型与取值 | 模板值 | 缺省行为与生效范围 |
| --- | --- | --- | --- |
| `llm_key` | 字符串 | `"${LLM_API_KEY}"` | 网关调用需要有效密钥。设置 `LLM_API_KEY` 后，加载器会将其填入此字段，因此可以省略 JSON 中的 `llm_key`。 |
| `exa_api_key` | 字符串或 `null` | `null` | 正式 CLI 的保留字段。环境变量模板单独预留了 `EXA_API_KEY`。 |

`llm_settings` 和 `runtime_settings` 都是 JSON 对象，下面按这两个对象列出子字段。

## `llm_settings` 模型与评估

| 字段 | 类型与取值 | 模板值 | 缺省行为与生效范围 |
| --- | --- | --- | --- |
| `model` | 模型 API ID 字符串 | `gpt-6.1-sol` | 省略时采用内置值 `gpt-5.6-sol`。正式入口要求它与控制角色策略的 Planner 模型一致，使用随附策略时应保留模板值。 |
| `base_url` | 网关 Base URL 字符串 | 空字符串 | 通常由 `LLM_BASE_URL` 填充。两个地址环境变量均未配置且 JSON 字段也省略时，主运行入口才回退到 `https://api.openai.com/v1`。模板中的空字符串需要通过上述配置填充。 |
| `system_model_chain` | 模型 API ID 数组 | `["gpt-6.1-sol"]` | 省略或设为 `[]` 时，由控制角色策略决定 Planner 模型。正式入口也接受仅包含该 Planner 模型的数组。 |
| `evaluation_mode` | `off`、`silent` 或 `active` | `off` | 缺省为 `off`。取值须与有效的 `model_profile.json` 一致。各模式的行为见下表。 |
| `evaluator_response_mode` | `native_strict_schema`，也接受别名 `json_schema` | `native_strict_schema` | 启用模型评估时生效，省略仍采用严格 JSON Schema。 |

| 评估模式 | 运行行为 |
| --- | --- |
| `off` | 使用框架验收检查，关闭模型评估。 |
| `silent` | 调用模型评估并记录观察结果，产物提交由框架的确定性验收决定。 |
| `active` | 调用模型评估，评估结果参与产物是否提交的判定。 |

要切换评估模式，同时更新有效模型档案和 `llm_settings.evaluation_mode`。启用 `silent` 或 `active` 时，评估策略中的模型和推理参数须与控制角色策略的 Evaluator 一致，还需要刷新相应的控制角色探测记录。 [模型与评估校验](../sgar_mvp/main.py#L1960-L2014) · [评估模式定义](../sgar_mvp/src/evaluation_runtime.py#L73-L82) · [产物提交判定](../sgar_mvp/src/artifact_lifecycle.py#L1237-L1350)

### 兼容字段与正式流程的固定值

| 字段 | 模板类型与值 | 缺省行为与生效范围 |
| --- | --- | --- |
| `max_tokens` | 整数，`8192` | 正式入口的执行器读取 `execution_max_tokens`，缺省为 `8192`。Planner 的令牌限制单独处理。 |
| `planner_max_output_tokens` | 整数，`32768` | 正式 Planner 首次请求固定使用 `32768`，按其自身的长度恢复规则处理截断。 |
| `max_retries` | 整数，`0` | 正式模型传输将 SDK 自动重试固定为 `0`。执行器的重试由对应调用层管理。 |
| `timeout` | 数字，`1200` 秒 | 正式模型传输的基础超时固定为 `1200` 秒。部分基准的事后答案验证会读取此字段并传给 SDK。 |
| `control_model_health_gate` | 字符串，`require_ok` | 兼容控制模型选择器缺省为 `require_ok`。正式入口使用已验证的角色探测记录，`release` 模式使用封存记录。 |
| `enable_control_model_failover` | 布尔值，`false` | 兼容选择器缺省为 `false`。正式入口按已验证的 Planner 角色选择模型。 |
| `enable_intelligent_resource_completion` | 布尔值，`false` | 兼容路由器的候选补全开关。正式入口固定关闭它，使用冻结候选池。 |
| `plan_compiler_response_mode` | 字符串，`native_strict_schema` | 正式编译器的响应模式来自已验证的编译角色，使用 `native_strict_schema`。 |
| `supplemental_model_ids` | 模型 ID 数组，`[]` | 缺省为空。这个列表可参与定价目录所需模型的校验，正式路由器使用冻结候选池，补充模型列表固定为空。 |
| `max_supplemental_models` | 非负整数，`0` | 兼容路由器的补充模型上限。正式入口固定为 `0`。 |
| `max_same_bundle_repair_attempts` | 非负整数，`0` | 缺省为 `0`，跳过兼容执行路径中同一资源组合内的修复。正值会开启该分支，实际执行还取决于是否已有应用计划和失败类型。 |
| `allow_plan_recovery` | 布尔值，`false` | 缺省为 `false`，关闭兼容执行路径的后续路由尝试和兜底分支。封存计划路径使用独立的恢复控制器。 |
| `max_eval_retries` | 非负整数，`0` | 正式入口把编排器这一阶段的评估重试固定为 `0`。产物评估的复审由独立的评估流程处理。 |

正式恢复策略由 [recovery_policy.json](../sgar_mvp/config/recovery_policy.json) 定义。随附策略为 `strict_plan_only`，最多调整两次计划，关闭全量生成兜底。 [执行分流](../sgar_mvp/src/orchestrator.py#L16341-L16369) · [恢复策略加载](../sgar_mvp/main.py#L3287-L3312)

## `runtime_settings` 运行目录与策略文件

路径字段接受非空字符串。相对路径从 `execorchestra/` 项目目录解析。四项策略或模型档案路径解析后必须指向项目目录内的现有文件。 [路径校验](../sgar_mvp/main.py#L695-L712)

| 字段 | 类型与取值 | 模板值 | 缺省行为与生效范围 |
| --- | --- | --- | --- |
| `runtime_authority` | `git` 或 `release` | `git` | 缺省为 `git`，使用当前 Git 工作区和已准备的就绪状态。`release` 使用封存发布校验，并要求配置激活的发布封印路径。`--runtime-authority` 优先。 [封存发布](MIGRATION.md#sealed-release) |
| `output_root` | 目录路径 | `runs` | 缺省为 `sgar_mvp/runs`。通过 `--output-root` 可覆盖此项，使用 `--run-dir` 可直接指定本次运行目录。 |
| `temporary_directory` | 目录路径 | `tmp` | 省略时沿用当前临时目录设置。配置后，启动时创建目标目录，并用于进程的 `TEMP`、`TMP`、`TMPDIR` 和 Python 临时文件。 |
| `pip_cache_directory` | 目录路径 | `.sgar_cache/pip` | 省略时沿用当前 `PIP_CACHE_DIR` 设置。配置后，启动时设置 `PIP_CACHE_DIR`。 |
| `control_role_policy_path` | 文件路径 | `sgar_mvp/config/control_role_policy.json` | 缺省为模板所列路径，定义控制角色的模型、推理和响应策略。 |
| `retrieval_policy_path` | 文件路径 | `sgar_mvp/config/retrieval_policy.json` | 缺省为模板所列路径。检索策略与当前索引对应，重建或恢复索引时应成对处理。 [索引生命周期](MIGRATION.md#index-lifecycle-and-rollback) |
| `evaluator_policy_path` | 文件路径 | `sgar_mvp/config/evaluator_policy.json` | 缺省为模板所列路径。主运行入口会校验文件路径，在 `silent` 或 `active` 模式下加载此策略。 |
| `model_profile_path` | 文件路径 | `sgar_mvp/config/model_profile.json` | 使用正式控制角色策略时，省略则回退到模板所列档案。该档案用于核对控制角色、评估模式和向量模型。 |
| `auto_refresh_control_receipt` | 布尔值 | `true` | 省略时为 `false`。为 `true` 时，使用 `git` 模式和默认模型档案的 CLI 会在启动阶段同步默认档案并刷新控制角色探测记录，除非已设置 `SGAR_SKIP_AUTO_CONTROL_PROBE=1`。 |

默认档案同步会更新本地 `config.json` 中的 Planner、模型链和评估模式，也会同步控制角色策略与检索策略中的相关字段。 [启动刷新逻辑](../sgar_mvp/main.py#L3614-L3645) · [档案同步实现](../sgar_mvp/scripts/sync_default_model_profile.py#L27-L57)

## 常见配置场景

- **更换网关或密钥**。更新 `.env` 中的 `LLM_BASE_URL` 和 `LLM_API_KEY`。更换网关后，按 [快速上手](QUICKSTART.md#4-generate-fresh-preparation-evidence) 更新受影响的探测记录和准备产物。
- **为一次运行指定输出位置**。在项目目录执行 `bash scripts/run.sh --query-file examples/task.txt --public-input-root examples --run-dir runs/my-task`，将示例中的输入路径换成自己的任务文件和输入目录。固定的输出根目录可以直接修改 `runtime_settings.output_root`。
- **复用已有控制角色探测记录**。完成显式准备和 `check` 后，可把 `auto_refresh_control_receipt` 设为 `false`。这会跳过启动时的自动刷新，运行时仍会校验已有记录。 [复用准备记录](QUICKSTART.md#4-generate-fresh-preparation-evidence)
