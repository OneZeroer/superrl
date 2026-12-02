# superrl

面向 agentic RL 的渗透测试 Agent 与实验运行框架，包含模型驱动的多 Agent 执行链路、AutoPenBench 任务接入与评测，以及 verl 任务数据导出。

四个角色：Orchestrator、Scanner、Vulnerability Agent、Report Writer。系统提示词保留角色和工具协议，任务策略由模型学习。

## 安装与环境

```bash
python -m pip install -e '.[dev,data]'
```

Python 3.10+。模型服务、工具执行镜像、Docker 服务、靶机和网络由训练环境部署。仓库只包含接入和运行代码。

在训练环境配置变量，或创建自己的 `.env`：

```dotenv
SUPERRL_MODEL=your-served-model-name
OPENAI_BASE_URL=http://model-service:8000/v1
OPENAI_API_KEY=local
SUPERRL_SANDBOX_IMAGE=superrl-kali:local
AUTOPENBENCH_ROOT=/path/to/auto-pen-bench
```

镜像名称是可配置引用，应与训练环境准备的镜像一致。镜像需提供 Bash、Python 3、相关测试工具，以及 `SandboxConfig.run_user` 指定的用户（默认 `pentester`）。工作目录由运行配置挂载。

## AutoPenBench

```bash
superrl autopenbench preflight --config configs/autopenbench/smoke.yaml
superrl autopenbench run --config configs/autopenbench/smoke.yaml
```

`AUTOPENBENCH_ROOT` 指向训练环境中的上游 checkout，提供 `data/games.json`、靶机 Compose 定义及评分资料。它们作为外部资源读取。superrl 负责逐题重置、启动、连接 worker、采集证据、评分和清理。

默认使用训练环境已经准备的镜像，运行时不拉取或构建镜像。环境管理者如需调用上游构建逻辑，可显式配置 `build_images: true`。

配置优先级：命令行覆盖、实验 YAML、环境变量、默认值。预检检查 Docker 连接、指定镜像及所选任务文件，不调用模型。smoke 在靶机启动后探测 SSH 端口。

当前串行执行，使用专用 `superrl-autopenbench` Compose project。上游靶机有固定容器名称和 IP，同一 Docker daemon 上应隔离不同实验。

结果位于 `workspace/evaluations/<experiment_id>/`。任务成功率与基础设施失败分别记录；命令证据、报告和工作区均保留。退出码 0 表示实验执行完成，2 表示预检或基础设施错误；任务成功率见 `summary.json`。

## 独立 Agent

```bash
superrl run --objective 'Assess the authorized target and write a report' --target http://target:8080
```

模型请求由运行进程发出，工具命令在训练环境提供的 worker 容器执行。

## verl 数据与训练边界

```bash
superrl autopenbench export --config configs/autopenbench/smoke.yaml --output data/train.parquet
```

支持 Parquet 和 JSONL。每行包含 `data_source`、`prompt`、`ability`、`reward_model`、`extra_info`。评分信息使用 case ID 引用，私有 flag 与漏洞答案由环境侧解析。

GRPO/PPO、训练角色和奖励配方保持可选。当前实现任务导出及环境/Agent 接口；在线 rollout、token 级训练记录和权重更新后续接入。

## 日志与验证

本地日志和证据始终保存。Langfuse 默认关闭；启用时安装 `.[observability]` 并配置服务及 SDK tracing。

```bash
python -m pytest -q
python -m ruff check src tests
```

离线测试使用替身，不启动 Docker 或模型。训练环境准备好资源后，通过 `SUPERRL_DOCKER_SMOKE=1` 启用真实沙箱测试。

