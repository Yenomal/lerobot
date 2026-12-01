## 独立 Runtime Server

这是一个独立的推理服务，不改动 `lerobot-rollout`，也不要求机器人侧加载 policy。

server 负责加载 checkpoint、运行 policy 和保存动作队列。通讯协议只定义观测、动作和确认消息；机器人类型、控制周期、动作执行和安全逻辑都由外部 client 自己负责。

### Runtime 管理的 VLM/FM（两张 GPU）

所有服务参数直接通过 CLI 指定，不使用 YAML：

```bash
uv run --extra remote lerobot-runtime-server \
  --checkpoint=/data/checkpoints/my_policy \
  --mode=process \
  --vlm-device=cuda:0 \
  --fm-device=cuda:1 \
  --host=0.0.0.0 \
  --port=8000 \
  --runtime-queue-size=64 \
  --streaming-horizon=50 \
  --streaming-watermark=35 \
  --inference-mode=stream-head-mean \
  --tactile-cfg-lambda=1.5
```

`--checkpoint` 可以是本地 checkpoint 目录，也可以是 Hugging Face Hub repo id。模型结构、processor 和 normalization 从 checkpoint 加载。`--runtime-queue-size` 是 server 每次推理后最多缓存的动作数；它不代表机器人控制频率。

FM 的 timestep 注入由 checkpoint 中的 `policy.use_noise_embedding` 控制，默认 `true`；
Runtime 加载该配置并沿用训练时的设置。此开关与 observation delay 的调制、embedding 和 token 开关独立。
`policy.use_noise_adarms` 控制 Pi0.5 的逐 token 时间调制，默认 `false`，Runtime 同样从 checkpoint 加载。

当 checkpoint 是启用 `policy.streaming=true` 的 SmolVLA 时，Runtime 会使用分阶段推理：

1. 后台线程异步编码下一次 observation 的 VLM prefix，并保存 KV cache；
2. 当前 action queue 继续由 FM/action expert 消费；
3. queue 进入 watermark 后切换到最新的 prefix cache；
4. 每个 session 独立维护 prefix cache、执行步数、action queue 和 reset 生命周期。

`--mode=local` 在当前 Runtime 进程内完成 VLM/FM 两阶段；`--mode=process` 会启动独立的
VLM worker 和 FM worker；两边分别使用 `--vlm-device` 和 `--fm-device`。每次切换到新的 VLM
prefix 时，process 模式通过进程间管道向 FM worker 提交一次 KV cache，并保留在 FM GPU 上；
随后使用同一 prefix 的调用只发送 cache 标识、当前 observation 和 delay 等动态条件。
VLM 的旧 prepared batch 不再发送给 FM，FM 始终对当前 observation 做预处理。
刷新会替换 FM 中的旧 cache；reset 或任务切换会清除缓存及标识，下次调用重新提交。

触觉类别、注入方式和接收范围由训练时的 `policy` 配置决定，Runtime 从 checkpoint 加载。
`--inference-mode` 决定动作如何从 FM 输出中取出，例如在位置 0 使用 `CA0` 或用 `CA0` 做 CFG。
训练字段见 [SmolVLA 触觉注入](#smolvla-触觉注入)。

触觉 history 由外部 RuntimeSession 统一采集：每个接受的新控制观测都追加一帧，
包括当前只消费已缓存动作、没有执行 VLM/FM 的步骤；未确认动作的重放不重复追加。
池容量覆盖已启用分支所需的历史跨度，启动时用首帧补齐。VLM 编码和 FM 推理分别
携带截至对应观测的固定历史快照，独立选取各自的帧。FM 沿用 checkpoint 的
`policy.fm_tactile_token_history_stride`（默认 1）。长度为 2、间隔为 5 时，取已接受观测中的
`t-5` 和 `t`。local/process 两种模式均传递同一观测流
中的历史，不再按 VLM 刷新或 FM 执行次数采样；reset、任务切换及断线后的新 session 清空 history。
历史原始值使用 checkpoint 中同名触觉 feature 的 normalization，避免漏归一化或重复归一化。
快照记录 Runtime 收帧的单调时间；这不替代传感器时间戳，也不自动重采样。
客户端上报观测的频率仍应与训练数据的采样频率对齐，Runtime 无法补回没有上报的传感器帧。

`--streaming-window-size` 指定各 `stream-head` 模式每轮一起积分和执行的动作数，同时也是下一次 FM
前向前窗口左移的步数。默认 `1`，取值为 `1` 到 `policy.streaming_chunk_size`，支持 `local` 和 `process`。
FM 每轮接收 `policy.chunk_size` 个动作 token。例如 `streaming_chunk_size=5`、`--streaming-window-size=3`
时，一次 FM 前向为每个 chunk 的前三个位置提供向量场，Runtime 依次返回窗口开头的三个动作，随后左移三位
并补三个噪声 token。普通 `stream-head` 显式设为 `5` 时，与 `stream` 使用同一条推理路径，包括启动采样。

VLM prefix 每隔 `--streaming-horizon` 减 `--streaming-watermark` 个已执行的动作刷新。
调度用的 horizon 默认取 checkpoint 的 `policy.chunk_size`，默认刷新间隔为 `policy.streaming_chunk_size`。
没有启用 `policy.streaming` 时，Runtime 保持普通的单阶段 chunk 推理路径。

`--inference-mode` 支持：

- `diffusion`：普通单阶段 full-chunk 推理，绕过 VLM/FM streaming prefix 和 head 调度；
- `stream`：初始化完整 action horizon 后，按 `streaming_chunk_size` 建立阶梯式
  diffusion-forcing 窗口。每个执行 chunk 清理窗口头部、左移一个 streaming chunk、补入新噪声，并用
  各位置自己的 timestep 更新未来窗口。内部窗口保留一个待执行 chunk，但 FM 前向只接收
  移除该 chunk 后的完整未来 horizon；Runtime 每次返回一个执行 chunk。
- `stream-head`：只对每个 streaming chunk 的 head（位置 `0, C, 2C, ...`）执行向量场积分，
  其中 `C=streaming_chunk_size`。设置 `--streaming-window-size=W` 后积分每个 chunk 的前 `W` 个位置；
- `stream-head-cache`：每个 chunk head 使用同一个动作 token 在 `--cache-delay` 个控制步前的
  原始向量场，并按当前的 timestep 积分；
- `stream-head-context-cfg`：对每个 chunk head 使用该 chunk 内后续 token 的向量场做 CFG 引导，
  再只更新各个 chunk head；
- `stream-head-mean` 使用同一个动作 token 在当前 chunk 内各位置已记录的场，以及当前 head 的场做均值。
- `stream-head-mean-ht` 对每个 chunk head 等权平均同一个动作 token 在 head 和 tail 的场。
  设置 `--inference-mode=stream-head-mean-ht` 即可。`C=5` 时，位置 `h` 使用
  `(v_t[h] + v_{t-4}[h+4]) / 2`，并按当前 timestep 积分。tail 历史尚未就绪时使用当前场。
  延迟由 `C-1` 决定。`C=1` 时直接使用当前场。
- `stream-head-tactile`：只在当前位置 `0` 使用 `CA0`
  的向量场替代 `A0`；其它 chunk head 仍使用对应的 `A` token。
- `stream-head-tactile-cfg`：当前位置 `0` 使用
  `v(A0) + tactile_cfg_lambda * (v(CA0) - v(A0))`；其它 chunk head 保持 `stream-head` 逻辑。
- `stream-head-mean-tactile-cfg`：当前位置 `0` 使用
  `v_mean(A0) + tactile_cfg_lambda * (v(CA0) - v(A0))`，其中 `v_mean(A0)` 包含当前
  `v(A0)`；其它 chunk head 保持 `stream-head-mean` 逻辑。

启动 `stream-head-cache` 时，在 Runtime 命令中设置 `--inference-mode=stream-head-cache --cache-delay=2`。
`--cache-delay` 默认为 `1`，取值为 `0` 到 `policy.chunk_size - 1` 的整数。`0` 使用当前场。
延迟按控制步计数。延迟为 `2` 时，位置 `h` 使用两步前在位置 `h+2` 为同一个动作 token 预测的场。
每轮执行多个动作时，历史只记录实际做过 FM 前向的时刻。cache 或 head-tail 需要的历史缺失时使用当前场，
mean 和 context CFG 使用同一 chunk 内已有的记录。会话重置或切换任务会清空历史。

SmolVLA 的 `--ema` 可以叠加到现有推理模式，在积分前平滑向量场。例如设置
`--inference-mode=stream-head-mean-ht --ema=0.6`。系数取 `[0, 1)`，默认 `0`，即关闭。
`0.6` 表示保留上一轮 EMA 的 60%，加上本轮所用向量场的 40%。
`local` 和 `process` 都支持这个参数。

在 `stream` 和各 `stream-head` 模式中，EMA 随同一个动作 token 左移。head 使用所选模式计算出的场
更新 EMA，其余位置使用本轮 FM 的原始场。新 token 以首次得到的场初始化，会话重置或切换任务时清空。
`diffusion` 和 streaming 的启动采样在单次 Euler 去噪的各步之间做 EMA，每次启动采样独立初始化。

三个 tactile 模式要求每次 FM 推理提供触觉观测并创建 `CA0`。Runtime 直接读取 checkpoint 中的配置。
独立 FM 触觉 K/V 使用 `use_fm_tactile_kv_cache=true` 和 `fm_tactile_kv_scope=ca0`。
训练时设置 `use_fm_tactile_kv_self_attention=true` 可同时在 FM self-attention 中注入触觉 K/V。
FM 触觉 token 使用 `use_fm_tactile_token=true` 和 `use_tactile_ca0=true`。
触觉 AdaLN-Zero 使用 `use_tactile_adarms=true` 和 `tactile_adarms_target=ca0`。
临时消融实验参数 `--exp-random-tactile`（默认关闭）支持 local/process Runtime，要求 SmolVLA
开启 FM 触觉 token 或独立 FM 触觉 K/V。开启后在预处理完成的触觉空间，用独立的 `N(0,1)` 随机值替代左右触觉输入，
每次新观测刷新，history 随随机帧维护，同次 denoising 复用；VLM prefix 不随机化。
独立 RNG 固定 seed=0，session reset 后重新开始，不消耗动作噪声的 RNG。
lambda CSV 的 `exp_random_tactile` 列标记该实验。启动时在原命令后追加 `--exp-random-tactile` 即可。
该实验检验对触觉输入的敏感性；随机值可能偏离真实触觉分布，不能单凭输出变化判断触觉是否有益。
`--tactile-cfg-lambda` 控制 `CA0` 相对 `A0` 的引导强度，默认值为 `1.5`。
该参数必须为有限的非负数，只对两个 tactile CFG 模式生效。`stream-head-tactile` 直接使用
`v(CA0)`，不受 lambda 影响。历史均值只保存原始 `A` 向量场，不包含 tactile CFG 修正。

当 checkpoint 设置 `policy.use_tactile_cfg_gate=true` 时，两个 tactile CFG 模式都改用
FM 最终最新一帧 tactile token hidden state 预测的逐样本 lambda：
`lambda = tactile_cfg_lambda_max * sigmoid(MLP(h_T))`，覆盖 `--tactile-cfg-lambda` 的固定值。
每次 FM forward 都重新预测；`stream-head-tactile` 仍直接使用 `CA0`，其它模式不应用 gate。
gate 默认初始 lambda 为 `0.5`、上限为 `2.0`。训练该 checkpoint 时只更新 gate，
冻结整个原模型，以 `MSE(v(A0) + lambda * (v(CA0)-v(A0)), target_0)` 监督；
mean 模式可以使用该 gate，但当前训练不模拟历史均值。无死区和额外 lambda 正则。

两个 tactile CFG 模式默认记录实际使用的 lambda（包括固定值和 gate 预测值）到仓库根目录
`log/tactile-cfg-lambda/${exp_name}/<UTC时间>_<PID>_<唯一标识>.csv`，不需要额外启动参数。
`exp_name` 优先从实际加载权重目录的 `resolved_experiment.yaml` / `experiment.yaml` 读取，
兼容 `config.json` 的 `exp_name` 和 `train_config.json` 的 `job_name`；缺失时使用 `unknown`。
每个控制步骤、每个 batch 样本记录一行，包含 UTC 时间、session、step、batch_index、推理模式、
lambda 来源（`learned` / `fixed`）、lambda、积分前 timestep 和 checkpoint 路径。
同一行还记录位置 0 两分支的差异：`ca0_a0_mse = mean((v(CA0)-v(A0))²)`、
`ca0_a0_rms = sqrt(ca0_a0_mse)`，以及 `a0_rms`、`ca0_rms` 和
`cfg_correction_rms = abs(lambda) * ca0_a0_rms`。均在归一化的 action 速度场空间计算，
只包含真实动作维度，不包含 padding。MSE 和 RMS 使用相同差异，后者方便与速度场幅度比较。
`ca0_a0_cosine_similarity` 记录 `dot(v(CA0),v(A0))/(norm(v(CA0))*norm(v(A0)))`，
范围为 `[-1,1]`：1 为同向，0 为正交，-1 为反向。同样排除 padding，在归一化的动作空间计算；
任一速度场 RMS 不超过 `1e-8` 时方向无定义，该列留空。
在线推理没有目标速度场，这些列衡量分支差异，不代表各分支的预测误差。
不同模型加载/进程使用独立文件，session reset 后 step 从零开始；训练 forward 和不使用 CFG 的模式不写日志。

有目标的 tactile-token 训练/离线评估 forward 还会输出 `tactile/a0_target_mse`、
`tactile/ca0_target_mse`、`tactile/ca0_a0_mse`、`tactile/ca0_a0_rms`、
`tactile/ca0_target_improvement`（A0 MSE 减去 CA0 MSE，正值表示 CA0 更好）和
`tactile/ca0_better_fraction`（CA0 的 MSE 严格更小的样本比例）。开启 gate 后另有
`tactile/fused_target_mse`。这些指标只比较位置 0，排除动作 padding 维度及位置 0 越过 episode
边界的样本，通过现有训练指标日志输出，不写推理 CSV，也不改变训练 loss。

head streaming 会把 action token 身份和窗口位置分开维护。窗口每前进一步，token 的历史
向量场跟着 token 移动；当同一个 token 到达 chunk head 时，才使用它在前面位置保存的字段
和当前字段做均值或 CFG。比如 `A0` 从 `v4` 滑到 `v0` 时，使用
`v4(A0), v3(A0), v2(A0), v1(A0), v0(A0)`。

对于 `streaming_chunk_size=C`，历史齐全时，位置 `h` 的 `stream-head-mean` 向量场为

```text
v_mean = (v_t[h] + v_{t-1}[h+1] + ... + v_{t-(C-1)}[h+C-1]) / C
```

### 通讯协议

协议实现位于 [`src/lerobot/runtime_protocol.py`](../src/lerobot/runtime_protocol.py)，使用长度前缀的 MessagePack 帧。每个控制周期的基本顺序是：

```text
client: OBSERVATION(sequence, features, task)
server: ACTION(action_id, action, queue_size)
client: CONTROL(op="ack", action_id)
```

`features` 是字符串到 NumPy 数组的映射，例如图像和本体状态。server 收到观测后，如果动作队列非空就取队列头；队列为空才调用 policy 生成新的动作块。server 返回动作后会保留 pending action，直到收到对应 `ack`；确认丢失时重发观测会得到同一个动作，不会跳过队列项。

多个 client 可以连接同一端口。首条请求的 `session_id` 绑定到当前 TCP 连接，每个 ID 同时允许一个连接。
在 SmolVLA `process` 模式下，各会话共享同一对 VLM/FM worker 和模型权重，FM 分别保存每个会话的去噪窗口和 GPU prefix KV。
同一 worker 串行处理请求。断连会释放对应会话的状态，使用同一 ID 重连时会创建新会话。

reset 使用：

```text
client: CONTROL(op="reset")
server: ACK(op="reset")
```

协议层不包含 `robot_type`、`action_fps`、相机名称或模型选择逻辑。client 应使用与 checkpoint 训练约定一致的 feature 名称和数组 shape；具体映射属于 client 或机器人应用。


## 训练

### 数据图像的 RGB/BGR 约定

训练配置通过 `dataset.image_color_order` 声明**解码后数组的实际颜色通道顺序**，
默认 `rgb`。对于解码后红蓝仍然颠倒的历史数据，配置：

```yaml
dataset:
  image_color_order: bgr
```

也可通过 `--dataset.image_color_order=bgr` 覆盖。训练入口会在图像增强之前将 BGR
转为 RGB，支持普通和 streaming 数据集、DataLoader 和 GPU 增强；留出评估集执行相同的
颜色转换，不执行随机增强。深度不受影响。使用数据集自身的图像统计量时，对应通道的
统计量也会交换；ImageNet 的 RGB 统计量保持其原始顺序。此配置保存在训练配置中，
不加入推理预处理器；新训练模型应接收 RGB 输入。

不能根据像素或 MP4 的 `pix_fmt` 自动推断历史数据是否把 BGR 当 RGB 写入。
`bgr` 不表示“相机曾输出 BGR”：若编码时已经正确声明输入为 `bgr24`，再解码为
`rgb24`，输出就是 RGB，应配置 `rgb`。可用画面中已知的红色/蓝色物体检查解码结果。

PyAV 是 FFmpeg 库的 Python 接口，二者没有固定的 RGB/BGR 差异；顺序取决于输入、
输出像素格式。PyAV 的 `VideoFrame.from_ndarray(bgr, format="bgr24")` 对应正确声明
BGR 输入；`frame.to_ndarray(format="rgb24")` 会转换为 RGB。FFmpeg 命令行读取
裸帧时用输入侧 `-pixel_format bgr24` 声明，输出裸帧时用 `-pix_fmt rgb24` 选择 RGB。
常见 MP4 内部使用 YUV，内部像素格式不能反映编码前是否错误解释过红蓝通道。

### EMA 权重平均（YAML 配置）

`ema` 是训练配置的顶层字段，与 `policy`、`optimizer` 同级，不要放在 `policy` 下面。
[`configs/default.yaml`](../configs/default.yaml) 默认是 `ema: null`（关闭）；在实验 YAML
中添加下面任意一种配置即可覆盖默认值。以下数值均为对应类型的代码默认值。

渐进增大衰减系数（`warmup`）：

```yaml
ema:
  type: warmup
  update_after_step: 0
  inv_gamma: 1.0
  power: 0.75
  min_decay: 0.0
  max_decay: 0.9999
```

使用默认参数时，只写 `ema: {type: warmup}` 即可。`warmup` 的衰减系数随平均更新次数增大，
并限制在 `min_decay` 和 `max_decay` 之间。

固定衰减系数（`constant`）：

```yaml
ema:
  type: constant
  update_after_step: 0
  decay: 0.999
```

幂函数衰减（`power`，EDM2 风格）：

```yaml
ema:
  type: power
  update_after_step: 0
  sigma_rel: 0.1
```

`sigma_rel` 控制平均窗口相对训练长度的宽度，取值范围为 `(0, 1/sqrt(12)]`。
切换类型时，使用对应的参数，例如 `decay` 只用于 `constant`，`sigma_rel` 只用于 `power`。

三种类型都支持 `update_after_step`：按实际执行的 optimizer 更新次数计数，前 N 次更新仅复制
当前权重，第 N+1 次仍复制用于初始化，之后开始加权平均。设置梯度累积时，不按 micro-batch 计数。
EMA 只平均可训练参数，使用 float32 保存平均值；训练过程中的环境评估使用 EMA 权重。

要在某个实验中关闭继承来的 EMA，显式写：

```yaml
ema: null
```

### SmolVLA streaming、时间与观测延迟

SmolVLA 的 policy 配置现在包含与 Pi05 实验对应的研究参数：

```yaml
policy:
  streaming: false
  streaming_chunk_size: 5
  streaming_attention_mode: bidirectional  # bidirectional | mask | causal | random_gate
  streaming_constant_weight: 0.2
  streaming_chunk_wise_weight: 0.8
  use_noise_embedding: true
  use_noise_adarms: false
  use_modality_count_bias: false  # FM logits subtract log(visible keys per modality).
  observation_delay_max_chunks: 0
  observation_delay_max_tokens: 0
  use_observation_delay_sincos: false
  use_observation_delay_embedding: false
  use_observation_delay_adarms: false
  use_observation_delay_adaln_zero: false
  observation_delay_zero_bypass: false
  use_observation_delay_token: false
```

数量偏置实验：设置 `policy.use_modality_count_bias: true`（默认 `false`）。仅对 FM query，
在已有 attention bias 之后、softmax 之前，对每个 key 减去 `log(n_visible)`。
模态分为 prefix（整个 VLM cache，含 state）、action（含 CA0）和辅助条件（tactile + delay 共组）。
归属由序列布局确定，数量按每次 attention 的布尔 mask 对每个样本、query 实时统计；
padding 和不可见 key 不计数，空模态不参与注意力。各 head 共用可见数量，匹配分数仍按 head 独立计算。
这等价于模态内 softmax 后，以各模态的平均指数分数归一化加权，不引入额外参数或 FM 前向。
VLM query 的 softmax 保持原样。self/cross 层均生效，但 cross 层只对实际提供的 K/V 分组：
当前 delay token 没有加入 cross K/V；开启触觉 cross 路径后，CA0 的 cross 归一化包含 prefix 和 tactile。
只有一个可见模态时，修正是 softmax 的常数平移，数学结果不变。

#### SmolVLA 时间与观测延迟条件

`use_noise_embedding` 控制 FM 输入端的 timestep 注入，默认 `true`：sin/cos 时间编码与
action embedding 拼接后经过 MLP。设为 `false`（训练 CLI：`--policy.use_noise_embedding=false`）时，
时间编码分支置零，保留 MLP 和 checkpoint 参数形状；动作加噪、timestep 采样与去噪积分照常执行。
该开关独立于 observation delay 条件，保存到 checkpoint 后也用于推理。

要使用 Master_Research / Pi0.5 的噪声等级注入路径，设置：

```yaml
policy:
  use_noise_embedding: false
  use_noise_adarms: true
```

该组合用 `Linear(x_t)` 作为 action token；时间条件为
`SiLU(Linear(SiLU(Linear(sin/cos(t)))))`。FM 每层 attention 和 MLP 前使用不带静态权重的
RMSNorm（epsilon 为 `1e-6`），由条件直接线性生成 scale、shift、gate，计算
`RMS(h) * (1 + scale) + shift`，残差为 `h + gate * branch`。最终输出 norm 也由时间条件调制。
调制投影和 gate 零初始化，与参考实现一致；新参数需要训练。

stream 的 `[B, L]` timestep 逐 token 编码，保留 chunk-wise 的时间差异，不会压成 batch 级条件；
`CA0` 复制 `A0` 的时间条件，tactile/delay 条件 token 使用 clean time `t=0`。
如同时开启 delay 的 AdaRMS 或 AdaLN-Zero，delay 编码与时间条件相加后共用这组 scale/shift/gate，
沿用已有 delay 编码方式，不再叠加另一组残差 gate。触觉的输入 embedding 和 token 路径仍由原开关控制。
两个 noise 开关都为 `true` 时，会同时启用输入端拼接与逐层调制；两个都为 `false` 时，关闭显式时间条件。
旧 checkpoint 缺少 `use_noise_adarms` 时默认 `false`，保留原有结构。

`bidirectional` 和 `mask` 使用同一组 action chunk 双向可见规则；`causal` 在
`streaming_chunk_size` 边界建立新的 attention block；`random_gate` 训练时为每个样本和
chunk 采样 `[epsilon, e]` 的连续 gate，并把 `ln(gate)` 作为跨 chunk 的 additive attention
bias。`random_gate` 推理时使用 bidirectional attention。Pi05 的 `attention_gate` 和
`learnable_gate` 不在 SmolVLA baseline 中实现。

`streaming_attention_mode` 控制 action chunk 之间的关系，与触觉 block 内部的双向/因果
attention 独立。开启 FM/VLM 触觉不会禁用 `random_gate`：随机 bias 只施加在 action→action
的跨 chunk 边，同一 chunk 的 bias 为零；prefix、触觉、delay 的边不施加该 gate。
开启 CA0 时，它继承 A0 对其他 action chunk 的 bias，并将 self key 换成 CA0，保持配套 mask 一致。
在只有 prefix/live tactile K/V 的 cross-attention 层中，没有 action K/V，因此没有 action 跨 chunk
gate 作用的边。原有触觉路由和隔离开关均保留。推理不采样随机 gate。

旧编码下（`use_observation_delay_sincos=false`），开启 `use_observation_delay_adarms` 后，
delay 经归一化和 MLP 编码，在 FM 每个 expert 层的
attention 和 MLP 前分别生成 scale/shift，执行 `RMSNorm(h) * (1 + scale) + shift`。
这是保留 RMSNorm 的 AdaLN 式调制，不再把该分支加到输入 action embedding 上。
调制投影零初始化；训练和 runtime 使用同一路径，runtime 每次根据当前 delay 调制，VLM prefix
cache 不包含 delay 条件。旧版 checkpoint 的 delay MLP 可加载，但新增的逐层调制参数需要训练，
无法等价复现旧版输入相加的行为。`use_observation_delay_embedding` 仍单独控制输入 embedding 相加。

`use_observation_delay_sincos=true` 将上述 delay 条件改为逐 action token 的相对观测时间：
采样的 `d` 是首个动作距观测的年龄，后续动作用 `d, d+1, ..., d+L-1`。
chunks 模式先用 `d * streaming_chunk_size` 换算成动作步；仅首个 delay 按配置上限截断，
后续 `d+i` 不归一化、不截断，采用标准 Transformer 频率 `10000^(-2k/H)` 的 sin/cos
编码，再经 `Linear(H,H) -> SiLU -> Linear(H,H)`。
embedding 路径将各自向量加到动作输入；AdaRMS/Zero 路径逐位置生成 scale/shift（及 gate），
保留原 RMSNorm；token 路径使用 `D0,...,D(L-1),[T,CA0],A0,...,A(L-1)`。
每个 `Di` 只能读取有效 prefix 和自身，`Ai` 读取自己的 `Di`，`CA0` 读取 `D0`。
触觉特殊 token 的隔离规则保留，`CA0` 与 `A0` 使用相同的 `d` 条件；同时开启多条 delay
注入路径时，各路径使用独立 MLP。输入 noise timestep 和 RoPE 保持原有机制。
该开关保存到 checkpoint，diffusion/stream/stream-head 都使用同一编码；即使 `d=0`，
各动作的位置条件仍是 `0,1,...,L-1`。默认 `false` 保留旧实验和 checkpoint；新路径须重新训练，
不能对旧 delay checkpoint 直接切换编码。delay 采样和历史帧选择规则保持原有实现。

`use_observation_delay_adaln_zero=true` 启用保留 RMSNorm 的 AdaRMSNorm-Zero 对照，与
`use_observation_delay_adarms` 互斥。沿用已有配置名；每个 expert 层的 attention/MLP 保留原有
RMSNorm（包括预训练权重、epsilon 和可训练状态），再由 `Linear(SiLU(delay_condition))`
生成 scale、shift、gate：`h = h + gate * Branch(RMSNorm(h) * (1 + scale) + shift)`。
投影全部零初始化，因此初始 expert block 为恒等映射，会关闭原预训练残差分支；这不是
保留预训练输出的 adapter，需要重新训练，不能直接复用 003 的逐层调制权重。
输入端 noise timestep、末尾 RMSNorm 和 delay 采样规则保持原有实现。配置保存进 checkpoint，
diffusion/stream/stream-head 推理自动使用相同结构，无需新增 runtime 参数。

`observation_delay_zero_bypass=true` 在独立的 delay Zero 路径上按每个样本首动作的 `d`
旁路调制（要求 `use_observation_delay_adaln_zero=true`、`use_noise_adarms=false`）：
`g=(d>0)`，`scale=g*scale_pred`、`shift=g*shift_pred`，残差 gate 为
`where(g, gate_pred, 1)`。因此 `d=0` 时整段 action 使用原有 RMSNorm 和普通残差相加，
而不是关闭 attention/MLP；`d>0` 保留原 Zero 行为。判定不使用 `d+i`，开启 sin/cos 时
也能旁路整个零延迟样本。此开关仅控制 Zero 层内调制，不屏蔽另行开启的 embedding/token
注入。训练和推理使用相同规则，配置随 checkpoint 保存；默认关闭以复现旧权重。
007 配置启用此开关，需要重新训练以比较效果；主干权重仍会更新，不保证输出等同于 001。
关闭 `use_observation_delay_sincos` 时，AdaRMS/Zero 恢复 `d/max_delay -> MLP`；只有
embedding/token 路径恢复可学习的 embedding table。

旧编码下开启 `use_observation_delay_token` 后，FM suffix 会加入一个 delay token。该 token 只能读取
VLM prefix KV cache 和自身，所有 action token 都可以读取它；delay token 不读取 action token，
因此不会改写 action 的噪声输入和 timestep 条件。它与 tactile token 使用独立的 attention mask。

当训练 batch 没有显式的 delay 字段时，policy 会按照配置的最大范围采样 delay；如果
batch 含有 observation history，policy 会选择对应的历史帧。tactile token history 在
训练时读取数据集历史，Runtime 推理时读取外部统一 history 的快照；直接 policy API 保留内部队列回退。

### SmolVLA 触觉注入

触觉实验先设 `policy.use_tactile: true`，再选择输入表示、注入方式和接收范围。
以下字段均位于 `policy` 下，默认值见 [configs/default.yaml](../configs/default.yaml)。

#### 1. 触觉类别

| 输入表示 | 配置 | 编码器接收的数据 |
|---|---|---|
| 参考和当前 marker 坐标 | `use_tactile_current_only: false`、`use_tactile_delta: false`（默认） | 每指的参考和当前两组 XY 坐标 |
| 当前 marker 坐标 | `use_tactile_current_only: true` | 每指当前帧的 XY 坐标 |
| marker 位移 | `use_tactile_delta: true` | 每个 marker 的 `current - baseline` |
| 离散触觉状态 | `use_tactile_hmm: true` | PCA 降维后由 HMM 因果推断的状态 ID，供 FM AdaLN-Zero 查表。并行开启的 token 或 K/V 路径仍编码 marker。 |

marker 路径还可选择归一化和右指镜像对齐、双指拼接或拆指、FM patch 及其整帧 MLP token 或 Transformer CLS。
历史长度和 stride 选择输入帧，TCN 每五个采样帧输出一个摘要。FM 和 VLM 各自从观测历史中取帧。

#### 2. 注入方式

| 路径 | 主要字段 | 触觉如何进入模型 |
|---|---|---|
| VLM prefix token | `use_vlm_tactile_token` | 触觉 token 追加到 VLM prefix，随 prefix 刷新写入缓存。 |
| FM suffix token | `use_fm_tactile_token` | 触觉 token 与动作一起进入 FM suffix。动作在 self-attention 和 cross-attention 层分别由 `use_tactile_self_attention` 和 `use_tactile_cross_attention` 控制读取。 |
| FM 独立 K/V | `use_fm_tactile_kv_cache` | 编码结果投影为各层的触觉 K/V。默认供 cross-attention 读取，`use_fm_tactile_kv_self_attention` 扩展到 self-attention 层。开启 `use_fm_tactile_serial_attention` 时，每层用独立的残差 attention 读取。 |
| FM AdaLN-Zero | `use_tactile_adarms` | 触觉条件生成每层归一化的 scale、shift 和残差 gate。条件来源可以是当前帧 marker 编码、HMM 状态或跨帧 CLS。 |

FM 分支使用当前 FM 请求对应的观测。可以同时启用多条路径，各路径应用自己的接收范围。
`fm_tactile_cls_injection` 进一步选择 CLS 的注入方式。CLS 可以和 patch 一起投影为 K/V，
作为 suffix token 单独更新，单独控制缓存 K/V 的层可见性，或交给 AdaLN-Zero。
使用独立 CLS 路由时，patch 仍走独立 K/V。FM suffix 中可选的 `S` 则在 FM 层内汇总触觉历史，
由 `use_fm_tactile_summary_token` 和 `fm_tactile_summary_only` 决定动作读取哪些触觉 token。

#### 3. 注入范围

`CA0` 是 `A0` 的单独副本，两者复用带噪动作输入和位置条件。
`first_chunk` 覆盖从 `A0` 起最多 `streaming_chunk_size` 个真实动作。
`all_actions` 覆盖整个真实动作窗口。

| FM 直接接收范围 | FM suffix token | FM 独立 K/V | FM AdaLN-Zero |
|---|---|---|---|
| 仅 `CA0` | `use_tactile_ca0: true`，`fm_tactile_all_actions: false` | `fm_tactile_kv_scope: ca0` | `tactile_adarms_target: ca0` |
| 首个 chunk | `use_tactile_ca0: false`，`fm_tactile_all_actions: false` | `fm_tactile_kv_scope: first_chunk` | `tactile_adarms_target: first_chunk` |
| 整个动作窗口 | `fm_tactile_all_actions: true`。若同时启用 `use_tactile_ca0`，`CA0` 也可读触觉。 | `fm_tactile_kv_scope: all_actions` | `tactile_adarms_target: all_actions` |
| 整个 FM suffix（含辅助 token） | — | — | `tactile_adarms_target: all_tokens` |

表中的 suffix token 列适用于 `use_fm_tactile_token`。以 `fm_tactile_cls_injection: token` 注入的 CLS
改用 `fm_tactile_kv_scope`，与同一配置中的 patch K/V 共用接收范围。
VLM 分支的图像、语言和 state 是否直接读取触觉由 `vlm_context_reads_tactile` 和
`vlm_state_reads_tactile` 控制。比较 `A0` 和 `CA0` 时，两者还可能通过其他路径获得触觉，
例如已融合触觉的 VLM prefix，或配置为全动作可读的 FM 分支。

以下配置在 UniVTAC 训练中使用两帧当前 marker 坐标，在 FM 的 self-attention 和 cross-attention 层
注入独立 K/V，直接提供给整个动作窗口。

```yaml
policy:
  use_tactile: true
  tactile_normalization: image_size
  use_tactile_current_only: true
  fm_tactile_token_history_length: 2
  fm_tactile_token_history_stride: 1
  use_fm_tactile_kv_cache: true
  use_fm_tactile_kv_self_attention: true
  fm_tactile_kv_scope: all_actions
```

#### FM 独立触觉 K/V

```yaml
policy:
  use_tactile: true
  use_fm_tactile_kv_cache: true
  use_fm_tactile_kv_self_attention: true
  fm_tactile_kv_scope: ca0
  fm_tactile_token_history_length: 4
```

读取范围可设为 `ca0`、`first_chunk` 或 `all_actions`。`ca0` 创建 `A0` 的副本 `CA0`，
仅开放 `CA0` 对这组 K/V 的读取。`first_chunk` 开放前 `streaming_chunk_size` 个普通动作，
`all_actions` 开放整个动作窗口。`fm_tactile_token_history_length` 指定原始触觉帧数，包含当前帧。
左右指拆成两个 token 时共享帧的 RoPE 位置。使用 TCN 时，历史长度须为 5 的倍数，每组取末帧的位置。

默认 8 个 FM cross-attention 层各有一对独立的 `Linear(720, 320)`。开启 self-attention 注入后，
8 个 FM self-attention 层各自增加一对同规格投影。两类层都用本层的 `A0` RoPE 位置给最新触觉 K 编号，
更旧的 K 按帧间距向前编号。FM 每次收到新观测时计算触觉 K/V，多个去噪步复用。
self-attention 读取 VLM prefix、触觉及 FM suffix 的 K/V。cross-attention 读取已投影的 VLM K/V 和触觉 K/V。
旧 checkpoint 缺少 `use_fm_tactile_kv_self_attention` 时默认为 `false`。

`policy.use_fm_tactile_patch_tokens: true` 将镜像对齐后的左右指按位置合成四通道点阵。
每帧按行优先切成六个 `4 × 3` patch，行起点为 `0, 3`，列起点为 `0, 3, 6`。
每块通过共享的 `48 → 720 → 720` MLP，再加对应的可学习二维位置向量。
同一帧的六块共用 RoPE 时间位置。历史长度为 2 时，先放上一帧的六块，再放当前帧的六块。
在 patch 模式下，`policy.use_fm_tactile_global_token: true` 会将同一帧镜像对齐后的两指坐标展成 252 维，
通过独立的 `252 → 720 → 720` MLP 生成整帧 token，并放在六个 patch token 之前。
同一帧的七个 token 共用 RoPE 时间位置，空间位置向量只加给 patch。两帧共 14 个触觉 token。
开关保存在 checkpoint 中，Runtime 自动读取。

`policy.use_fm_tactile_transformer: true` 在六个带空间位置的 patch token 前加入同一个可学习的 CLS。
`policy.fm_tactile_transformer_num_layers` 设置层数，默认 1。每帧独立执行双向 self-attention 和 FFN，
Q/K/V 均来自该帧的 7 个触觉 token。输出按原顺序送入 FM K/V projector，两帧共 14 个 token。
该模式使用 CLS 汇聚整帧特征，配置中设置 `use_fm_tactile_global_token: false`。

`policy.fm_tactile_cls_injection` 控制 Transformer 输出的 CLS 如何进入 FM。
默认 `joint_kv` 按帧将 CLS 和 patch 一起投影成 K/V。
`token` 将各帧的 CLS 放进 FM suffix，通过 self-attention 读取。
`use_tactile_cross_attention: true` 同时让 FM cross-attention 层从本层的 CLS hidden state 生成并读取 K/V。
`cross_attention` 将 CLS 投影成 K/V，拼接到读取 VLM prefix 的 FM cross-attention 中。
`use_fm_tactile_cls_kv_self_attention: true` 且开启 `use_fm_tactile_kv_self_attention` 时，FM self-attention 也读取缓存的 CLS K/V。
该模式可通过现有的 `use_fm_tactile_serial_attention: true` 将触觉 K/V 切换到串行 attention。
`adaln` 按时间顺序拼接各帧 CLS，经过条件 MLP 后调制 FM 每层的 attention 和 FFN。
AdaLN 模式需开启 `use_tactile_adarms`，接收位置由 `tactile_adarms_target` 控制。
Token 和 CA 模式的接收位置由 `fm_tactile_kv_scope` 控制。
各模式均将六个 patch 的输出交给 FM K/V projector。

`policy.fm_tactile_cls_attention: cls_reads_patches` 让 CLS 读取同帧 patch，patch 之间继续双向互读。
该设定屏蔽 patch query 对 CLS key 的访问。默认 `bidirectional` 让同帧全部 token 互读。

训练时设置 `policy.use_fm_tactile_serial_attention: true`，并开启 `use_fm_tactile_kv_cache`。
每个 FM 层在原 attention 残差后、MLP 前，用更新后的隐藏状态生成 Q，单独读取触觉 K/V。
串行分支沿用 15 个 Q head 和 5 个 K/V head，使用独立的 Q/O 投影，O 投影零初始化。
`fm_tactile_kv_scope` 控制触觉接收位置。checkpoint 保存开关，Runtime 按同一结构加载。

#### FM 触觉 token 的 cross-attention

让 FM 的触觉接收分支在 cross-attention 层也读取当前触觉，训练配置设置：

```yaml
policy:
  use_tactile: true
  use_fm_tactile_token: true
  use_tactile_cross_attention: true
  use_tactile_ca0: true  # 原 CA0 隔离模式；false 则由首个执行 chunk 的 action 直接接收。
  use_tactile_adarms: false
```

`use_tactile_cross_attention` 默认 `false`，要求 `attention_mode: cross_attn`，并使用 FM 触觉 token 或 CLS suffix token。

`use_tactile_self_attention` 默认 `true`，独立控制 self-attention 层中 action 接收分支
读取 FM 触觉 K/V。接收范围由 `fm_tactile_all_actions` 和 `use_tactile_ca0` 决定。
设为 `false` 只移除这些 self-attention 读取边，不改变触觉内部双向/因果 mask、触觉读取 prefix、
action–action attention 或 VLM 侧触觉规则；cross-attention 使用自己的开关和原始路由 mask，
不会因为关闭 self 路径而同时失效。旧 checkpoint 缺少新字段时保留 `true`。

| use_tactile_self_attention | use_tactile_cross_attention | FM action 如何直接读取 FM 触觉 |
|---|---|---|
| true | false | 仅 self-attention 层（原默认） |
| false | true | 仅 cross-attention 层 |
| true | true | 两类层都读取 |
| false | false | 不直接读取 FM 触觉；触觉内部编码仍执行 |

这些开关启用已有层中的读取路径，不会增加 self/cross 层数；cross 层是否存在仍由
`attention_mode` 和 `self_attn_every_n_layers` 决定。开启独立 `use_tactile_adarms` 时，
即使两条 attention 读取路径都关闭，action 仍可通过触觉 AdaLN 调制接收信息。

开启后，FM cross-attention 的 K/V 为「缓存的 VLM prefix + 当前 FM tactile block 的独立 K/V 投影」。
每层投影整个 tactile block 的 hidden states。触觉 query 按 block 内的双向或因果 mask 读取，
动作接收分支遵循同一套 FM 触觉路由，其余 action 和 delay query 在 cross-attention 层只读 prefix。
触觉只随 FM 请求刷新，不加入 VLM token 或复用的 prefix KV cache，无需重跑 VLM。
这条路径需要训练新增 K/V 投影（PEFT 下也会完整保存、训练），不增加 FM 前向次数。
要让普通动作跳过独立触觉调制，可关闭 `use_tactile_adarms`，或将 `tactile_adarms_target` 设为 `ca0`。

#### FM AdaLN-Zero

触觉逐层调制沿用配置名 `use_tactile_adarms`：同时设置 `use_tactile: true` 和
`use_tactile_adarms: true` 后，当前帧左右手 marker 经编码器和条件 MLP，传入 FM 每层
attention / MLP 的独立 AdaLN-Zero 投影。底层保留 RMSNorm，计算
`norm(h) * (1 + scale) + shift`，残差为 `h + gate * branch`；scale、shift、gate
的投影权重和偏置全零初始化。仅使用这一组 gate 时，采用调制的 token 在初始化时经过恒等 expert block。
触觉条件按动作观测刷新，不写入 VLM prefix cache，也不再直接加到 action embedding。
与 noise AdaRMS 或 delay AdaLN-Zero 同时开启时，两路 residual gate 相加，避免零 gate
相乘阻断梯度；触觉不调制最终输出 norm。`use_fm_tactile_token` 可独立开启。
旧版 `use_tactile_adarms` 的输入相加实现已替换，旧触觉 checkpoint 需要重新训练或微调新增投影。

`tactile_adarms_target` 独立控制 scale、shift 和 residual gate 的应用范围。训练与推理使用同一设置。

| `tactile_adarms_target` | 直接接受触觉调制的 FM token |
|---|---|
| `all_tokens` | 整个 FM suffix。默认值，旧 checkpoint 缺省时也使用此值。 |
| `ca0` | 仅 `CA0`。独立创建 `A0` 的动作副本，并将副本纳入 `A0` 的训练 loss。 |
| `first_chunk` | 首个 `streaming_chunk_size` 个真实动作，最多覆盖整个 horizon。 |
| `all_actions` | 整个 horizon 的真实动作。 |

`tactile_adarms_per_token: true` 给每个 FM token 的触觉条件加上固定的正余弦位置编码，
使同一层的投影可以为不同 token 生成各自的 scale、shift 和 gate。动作位置从 `A0=0` 开始，
`CA0` 存在时位于 `-1`。默认 `false`，接收调制的 token 共享每个样本的触觉条件。
Runtime 从 checkpoint 读取此设置。

例如纯 AdaLN-Zero CA0 实验可设置以下训练参数。Runtime 使用 `--inference-mode=stream-head-tactile`
读取 `CA0` 的向量场，也可以选用已有的 tactile CFG 模式。`first_chunk` 和 `all_actions` 在普通 `stream`
或 `stream-head` 模式直接调制真实动作。后续动作能否通过 action–action attention 间接接收触觉，取决于动作 attention mask。

```yaml
policy:
  streaming: true
  use_tactile: true
  use_tactile_adarms: true
  tactile_adarms_target: ca0
  use_fm_tactile_token: false
```

用 UniVTac 的离散触觉状态调制 FM 时，训练配置同时开启 `use_tactile`、
`use_tactile_adarms` 和 `use_tactile_hmm`。每个任务使用自己的 `meta/hmm.json`。
训练在 DataLoader 出 batch 后按 episode 按需计算并在内存中缓存因果状态。
Runtime 从 checkpoint 读取同一套 PCA 和 HMM 参数，每收一帧就更新状态概率，reset 或任务切换时重置。
状态 ID 从 0 到 7，查表得到与 delay 条件同宽的 embedding。触觉残差 gate 从零增量开始。

#### FM suffix token

开启 `use_fm_tactile_token` 后，触觉不会写入 VLM prefix cache，而是在每次新的 FM inference
调用开始时重新编码，并贯穿该次 denoising。触觉 MLP 为 `504 → 720 → 720`（UniVTAC 默认配置），
隐藏层和输出层均跟随 FM expert hidden size，不再包含 `tactile_token_proj`。
`fm_tactile_all_actions=false` 时，沿用下述默认路由。
设置 `use_tactile_ca0=true` 时，FM suffix 使用 `T0, ..., T(H-1), CA0, A0, A1, ...` 布局：`CA0` 复制 `A0` 的 noisy
action 输入和位置条件。self-attention 中，`CA0` 与 `A0` 读取相同的其他 action token
（遵循 streaming attention mask），各自可以读取自己，但互不可见；只有 `CA0` 动作分支可以读取触觉 block。
触觉 block 默认内部双向可见，只读取有效 prefix 和触觉 block，不读取 delay、CA0 或 action。
其他 action 可以按原动作 mask 读取 `A0`，不能读取 `CA0` 或触觉 block，因此不会间接接收触觉。
要同时隔离独立触觉调制，可关闭 `use_tactile_adarms` 或设置 `tactile_adarms_target=ca0`。

`use_tactile_ca0` 默认 `true`。设为 `false` 时，FM 触觉 token 分支走首 chunk 路由；
`tactile_adarms_target=ca0` 仍可独立创建 `CA0`。
首个执行 chunk，即位置 `0..min(streaming_chunk_size, action_count)-1` 的 action，直接读取整个 FM
触觉 block；其它 action 不直接读取 FM 触觉。上述首个 chunk 同时屏蔽 prefix 中的 VLM 触觉 token
K/V，但仍读取图像、语言和 state。此规则按动作位置选择，不按浮点 timestep 是否等于 0.1 判断；
例如 `streaming_chunk_size=5` 时接收分支是 A0–A4。
这里屏蔽的是直接 attention 边：图文 K/V 可能已融合 VLM 触觉，其它 action 也可能通过 action–action
attention 间接获得 FM 触觉。现有 action–action mask 保持不变。
两种模式均保持原有触觉内部双向/因果 mask、TCN、历史长度、clean time 和 delay 控制。
无 CA0 时，普通 action 的 flow-matching MSE 无额外 CA0 重建项或 CA0/A0 对比指标。
`use_tactile_cfg_gate` 依赖 FM 触觉 token 创建的 `CA0`。三个 tactile head 推理模式也支持 AdaLN-Zero 创建的 `CA0`。
旧 checkpoint 缺少 `use_tactile_ca0` 字段时默认使用 `true`；已保存的显式 `false` 仍保持无 CA0 模式。

`fm_tactile_all_actions=true` 让整个 horizon 的普通 action 直接读取 FM 触觉。
同时开启 `use_tactile_ca0` 时，CA0 也读取 FM 触觉，CA0/A0 诊断会比较两个都带 FM 触觉的分支。
训练与缓存推理都应用这个范围。VLM 触觉的可见性和 action–action attention 仍由各自的 mask 决定。

`use_fm_tactile_summary_token=true` 在 FM 触觉历史和 CA0/action 之间追加一个可学习的
汇总 token `S`。它读取整个触觉 block，沿用 FM 触觉读取 VLM prefix 的规则，
与最新触觉帧共用 RoPE 位置。历史触觉不能读取 `S`。开启
`fm_tactile_summary_only` 时，有权读取 FM 触觉的动作只从 `S` 获取 FM 触觉，
要求关闭 `use_tactile_adarms`。设为 `false` 时动作可同时读 `S` 和触觉历史。
两种模式均沿用 FM 的 self/cross-attention 开关。

`use_fm_tactile_summary_aux_loss=true` 启用一个 MLP，从最终 `S` hidden state 并行重建
当前帧左右指特征，并预测 +5/+10/+15 帧相对当前帧的特征变化。预测误差按有效 offset
归约后乘以 `fm_tactile_summary_aux_weight`，再加到动作 loss。未来帧只用于辅助标签，
越过 episode 的位置从 loss 中排除。开关关闭时不会构建预测头，也不会请求未来触觉帧。
Runtime 只运行策略，预测头不参与出动作。
训练日志会分别记录 `action_loss`、加权后的 `tactile/summary_aux_loss` 和总 `loss`。
训练输出目录下会持续追加 `training_metrics.jsonl`，每个 `log_freq` 周期保存一条 rank-reduced
训练记录。断点续训会继续追加到同一个文件。

`fm_tactile_stop_gradient_to_vlm=true` 使 FM 触觉及 `S` query 读取 stop-gradient 的
VLM prefix K/V。动作和 CA0 直接读取 prefix 的梯度保留，FM 的 cross K/V 投影仍可训练。
`fm_tactile_token_history_length` 和 `vlm_tactile_token_history_length` 分别指定两侧包含当前帧的历史长度。
两者默认 `null`，各自回退到旧配置 `tactile_token_history_length`（默认 1），兼容已有实验与 checkpoint。
显式设置任意一侧的新字段只覆盖该侧，另一侧保持自己的配置或兼容回退值。
`use_tactile_tcn=true` 时，每帧先独立经过 MLP，再经过两层因果 TCN
（kernel=3、dilation=1、1，感受野5帧），取输出位置 `4,9,14,19,...`，每5帧生成一个局部摘要。
TCN 输入、隐藏层和输出宽度统一为 FM expert hidden size（默认720），不再提供 `tactile_tcn_width`。
不额外池化，不新增配置参数。已启用分支的历史长度必须是5的倍数：5→1、10→2、20→4个摘要。
摘要保留末帧的 RoPE 时间位置（相对于触觉 block 起点为4、9、14、19），后续 action 位置仍连续。
VLM/FM 按各自配置的历史长度独立压缩；拆指时左右指放在 batch 维，共享同分支的 TCN，
每个摘要时段得到左右两个 token。例如 VLM 20帧→8个、FM 5帧→2个，时间顺序仍从旧到新。
旧256维/最终单token TCN 的权重不兼容新结构及语义，需要重新训练；旧字段在配置加载时移除，
不代表旧 TCN 权重可自动迁移。未开启 TCN 的权重行为不变。
`use_tactile_tcn=false` 时跳过 TCN，每帧 MLP 输出按从旧到新的顺序直接组成触觉 block，
此时各侧 `H` 等于自己的历史长度。训练读取足以覆盖两侧历史及 VLM delay 的窗口，再独立截取；Runtime 按 session
维护可容纳两侧所需长度的共享池，启动时不足的历史用第一帧补齐，reset 后清空。
所有触觉 token 使用 clean noise time；CA0 保持与 A0 相同的 noise/delay 条件和 RoPE 位置。
action RoPE 从 A0 开始连续递增，CA0 复用 A0 位置，不额外占用一个位置。
例如忽略 prefix/delay 的位置偏移，3 帧触觉的 `T0,T1,T2,CA0,A0,A1,A2` 位置为
`0,1,2,3,3,4,5`，训练和缓存推理一致。

若要使用触觉历史内部的因果注意力：

```yaml
policy:
  use_tactile: true
  use_fm_tactile_token: true
  use_tactile_tcn: false
  fm_tactile_token_history_length: 10
  use_tactile_causal_attention: true
```

每个 `Ti` 只读取自己及更早的 `T0..Ti`，仍可读取有效 prefix；CA0 继续读取整个触觉 block，
普通 action 和 delay 不读取触觉。self-attention 与开启触觉 cross-attention 时的 live K/V
使用相同的因果规则。该开关默认 `false`，与 TCN 模式互斥，保存至 checkpoint 后推理自动使用。

要让触觉 token 不读取 VLM 的图像、语言及 state prefix，设置：

```yaml
policy:
  tactile_no_vlm_attention: true
```

要求 `use_fm_tactile_token=true`，可与 TCN、直接拼接的双向或因果触觉 block 配合。
只屏蔽触觉 query 到 VLM prefix K/V 的 attention，CA0 和普通 action 仍按原规则读取 prefix，
CA0 仍读取整个触觉 block。noise time、delay 调制和 RoPE 不变。
训练与缓存推理的 self/cross-attention 均应用该限制；没有触觉 live K/V 的 cross 层中，
触觉 query 无可见 key 时 attention 输出为零。开关默认 `false`，保存到 checkpoint 后推理自动使用。

旧版 `960 → 960` 触觉编码器及额外投影与该结构不兼容，需要重新训练触觉参数。

#### marker 预处理和拆指

marker 位移输入实验使用 `policy.use_tactile_delta: true`（默认 `false`）。原始单指输入为
`[baseline/current, 63 markers, x/y]`；在模型中逐 marker 计算 `current - baseline`，
每指由 252 维降至 126 维，两指仍按左、右顺序拼接，MLP 输入从 504 维变为 252 维。
该开关同时作用于 VLM/FM 各自的 MLP、TCN 输入和重建目标，不改变历史长度及 token 数量。

只编码当前坐标时，设置 `policy.use_tactile_current_only: true` 和 `policy.use_tactile_delta: false`。
每一帧取 `markers[..., 1, :, :]`。单指 126 维，双指拼接 252 维。FM 独立触觉 K/V、FM/VLM
触觉 token 和基于 encoder 的 AdaLN-Zero 共用这个输入选项。Runtime 读取 checkpoint 中保存的设置。

`policy.tactile_normalization: image_size` 在 processor 里将 baseline 和 current 的 x/y
分别除以 320 和 240，适用于当前帧和历史帧。模型随后按配置选择输入表示。
`legacy` 下绝对坐标采用数据集归一化，位移使用原始坐标差。数据集和 Runtime 提供原始 `[2,63,2]`。
归一化模式随 checkpoint 保存。选择位移或当前坐标时，MLP 输入宽度减半。

`policy.use_tactile_mirror: true` 将 UniVTAC 的右指点阵水平翻转到左指的坐标方向。
每帧将两指的 marker 组织为 `[7 行, 9 列, 2 指, 2 坐标]`，随后按单指或双指模式展开给 MLP。
右指反转 9 列，位移模式对 x 取负，绝对坐标模式使用 `image_size` 归一化并对 x 做 `1 - x`。
同时编码参考与当前坐标时，两套点阵分别做相同的变换。训练和 Runtime 使用 checkpoint 中的开关。
该选项使用 UniVTAC 插孔数据的行优先 marker 编号。

单指独立 token 模式使用 `policy.use_tactile_finger_tokens: true`（默认 `false`）：

```yaml
policy:
  use_tactile: true
  use_tactile_delta: true
  use_tactile_finger_tokens: true
  use_fm_tactile_token: true
  use_vlm_tactile_token: true
```

同一分支内，左右指共享同一个 MLP。位移和 current-only 模式每指 126 维，baseline 与 current 一起输入时每指 252 维。
左右指分别经过 MLP 和可选 TCN，TCN 沿各指自己的时间轴计算；VLM/FM 两侧的 MLP、TCN 和
finger ID 表完全独立。各侧使用 `nn.Embedding(2, expert_hidden_size)`，左 ID=0，右 ID=1，
将查表得到的向量加到该指 MLP/TCN 输出；VLM 侧随后再通过 VLM projector。

历史长度仍按帧计数。关闭 TCN 时，各侧 `H` 帧生成 `2H` 个 token，排列为
`L_old,R_old,...,L_current,R_current`；开启 TCN 时，分别融合左右指历史，每5帧生成一组左右摘要，
例如20帧排列为 `L4,R4,L9,R9,L14,R14,L19,R19`。同帧左右指共享一个 RoPE 时间位置，
finger embedding 区分左右；后续 action 的位置仍连续。
触觉内部因果 mask 按帧执行：同一帧两指可互相读取，不能读取未来帧；双向模式整个触觉 block 互通。
cross-attention、模态数量 bias、CA0/首 chunk 路由和 VLM 触觉隔离均按实际 token 数生效。
CFG gate 读取最新左右两个 FM hidden 的均值；重建 probe 共用 decoder，分别重建当前左右指后合并 MSE；
独立 tactile AdaLN 调制读取最新两指编码的均值。ID 表在 PEFT 下完整训练、保存。
开启此模式改变 MLP 输入维度并增加 ID 参数，需训练对应参数，不能直接套用两指拼接模式的旧权重。

#### VLM prefix token

VLM 侧触觉模式可单独开启，也可与 FM 触觉同时开启：

```yaml
policy:
  use_tactile: true
  use_vlm_tactile_token: true
  use_fm_tactile_token: false  # FM 分支开关；设为 true 可同时启用两套独立编码器。
  use_tactile_tcn: false
  vlm_tactile_token_history_length: 7
  fm_tactile_token_history_length: 3
```

VLM prefix 顺序为 `[图像, 语言, state, VLM触觉block]`。触觉与图像/语言双向可见，
触觉默认不读取 state；图像/语言继续不读取 state。state 保持原来的 prefix 可见关系，
不直接读取后追加的触觉。有效帧和 padding mask 同时生效。

`vlm_tactile_reads_state` 默认 `false`，保持触觉不读 state；设置
`policy.vlm_tactile_reads_state: true` 则允许 VLM 触觉 query 读取 state token。
该开关仅控制这个方向，不改变 state/图像/语言读取触觉的规则，也不改变 FM 侧的 mask。
若 `tactile_no_vlm_attention=true`，触觉仍不读取整个 VLM 上下文（包括 state），该限制优先。
配置随 checkpoint 保存，旧 checkpoint 缺少此字段时默认保持屏蔽，训练与缓存推理一致。

反方向由 `vlm_state_reads_tactile` 独立控制，默认 `false`。允许 state 读取 VLM 触觉时设置：

```yaml
policy:
  use_tactile: true
  use_vlm_tactile_token: true
  vlm_state_reads_tactile: true
  vlm_context_reads_tactile: true
```

state 可以读取整个 VLM 触觉 block，不改变图像/语言的读取规则，也不改变 FM mask。
`vlm_context_reads_tactile=false` 是更强的全局限制，仍会禁止 state 读取触觉。
`tactile_no_vlm_attention` 只限制触觉 query，不阻止 state 读取触觉。
与 `vlm_tactile_reads_state=true` 同时开启时，state 和 VLM 触觉可以双向交互。
该配置保存到 checkpoint，旧 checkpoint 缺少该字段时保持 `false`。

若要切断两条触觉直接回流路径，可设置：

```yaml
policy:
  use_tactile: true
  use_vlm_tactile_token: true
  use_fm_tactile_token: true
  use_tactile_ca0: false
  vlm_context_reads_tactile: false
  fm_tactile_reads_vlm_tactile: false
  tactile_no_vlm_attention: false
```

`vlm_context_reads_tactile=false` 屏蔽所有 VLM 非触觉 query（图像、语言、state）读取 VLM 触觉 K/V。
VLM 触觉仍可读取图像/语言及自身 block；是否读取 state 由 `vlm_tactile_reads_state` 独立控制。
`fm_tactile_reads_vlm_tactile=false` 仅屏蔽 FM 触觉 query 读取 VLM 触觉 K/V，
保留 FM 触觉读取图像、语言、state prefix 的能力。两个开关默认 `true`（允许），可独立控制；
显式关闭时，第一个要求 VLM 触觉开启，第二个要求两侧触觉都开启。训练和缓存推理的 self/cross 层均生效。
`tactile_no_vlm_attention=true` 的范围更大，会继续屏蔽触觉读取整个 VLM 上下文。

结合无 CA0 模式，首个执行 chunk 直接读 FM 触觉，后续 action 保持读取 VLM 触觉，
两个触觉编码分支不再经上述两条直接边混合。这里只隔离指定的直接 attention 边：
后续 action 和 delay token 仍可能读 VLM 触觉，再经原有 action–action 或 delay 路径传给首个 chunk；
这些间接路径按实验要求保留，因此不承诺最终 action 表征的完全隔离。

触觉配置统一使用正向读取命名：`true` 表示允许，`false` 表示禁止。旧 checkpoint 和 YAML
在加载时自动转换：`use_tactile_token → use_fm_tactile_token`、
`state_reads_vlm_tactile → vlm_state_reads_tactile` 原值不变；
`vlm_tactile_mask_state → vlm_tactile_reads_state`、
`vlm_no_tactile_feedback → vlm_context_reads_tactile`、
`fm_tactile_no_vlm_tactile_attention → fm_tactile_reads_vlm_tactile` 取值取反。
旧字段不再写入新 checkpoint；同一层配置同时包含新旧名时，新名优先，分层 YAML 仍由后代配置覆盖父配置。
旧 CLI 布尔参数同样转换，建议新实验直接使用新名。
TCN 开关也统一改为 `use_tactile_tcn`，旧名 `use_tactile_token_history` 按原值转换；
关闭 TCN 仍保留历史帧，只跳过时间压缩。

两分支独立控制历史长度，共享 TCN 开关、触觉内部因果开关和 `tactile_no_vlm_attention`，
但 MLP/TCN 的参数完全独立。默认均为 `504 → 720 → 720`；TCN 输出也为 720 维，
VLM 侧额外经过 `vlm_tactile_projector: 720 → VLM hidden size`（默认 960）。
TCN 的 `tactile_token_out`（VLM 侧为 `vlm_tactile_token_out`）保留为 `720 → 720` 的
可学习线性投影，用于重新组合融合后的特征通道；token 数量由每5帧取一个 TCN 输出控制，
并非由这个投影层压缩。
未拆指时，关闭 TCN 两边各有对应历史长度的 token，开启时数量为各自历史长度除以5；拆指模式数量加倍。
VLM 侧无 FM noise/delay AdaLN，
使用普通 VLM RMSNorm；其 RoPE 位置在 state 后连续递增。

`use_tactile_causal_attention` 只约束触觉 block 内部的直接边；当图像/语言与触觉双向交互时，
后层触觉仍可能经图像/语言间接读取较新的触觉信息。若同时开启 `tactile_no_vlm_attention`，
触觉不读取图像/语言，但图像/语言仍读取触觉。

VLM 触觉及其对图像/语言的影响写入 KV cache，随 prefix 刷新；FM 使用当前观测的触觉。
Runtime 统一维护原始触觉历史，再向 VLM/FM 提供对应观测时刻的快照，各侧独立截取自己的长度。
VLM 低频刷新只影响缓存的新鲜程度，不改变历史帧的采样间隔。训练时 VLM 触觉历史与采样
delay 对应的图像/state 对齐，FM 保留最新历史。不经过 Runtime 的直接 policy API 仍保留内部
历史队列作为兼容路径；Runtime 提供历史窗口时不再更新内部队列。
开启 VLM 触觉后普通 A0 也可通过 prefix 获取触觉，因此 CA0/A0 对比仅隔离额外的 FM 触觉路径。
该模式默认关闭，不新增 Runtime CLI；按 checkpoint 配置自动加载，新增 VLM 编码器须训练。

#### 触觉重建探针

触觉重建探针训练可设置：

```yaml
policy:
  use_tactile: true
  use_fm_tactile_token: true
  use_tactile_cfg_gate: false
  use_tactile_reconstruction: true
  tactile_reconstruction_hidden_dim: 256
```

从完整的 tactile-token checkpoint 初始化，冻结整个原模型（包括触觉编码器），
只训练新增的 `Linear → SiLU → Linear` 重建 MLP。输入为 `_encode_tactile()` 输出：
开启 TCN 时取历史 TCN 和 `tactile_token_out` 之后的融合特征；关闭 TCN 时取历史 block
中最新一帧的触觉 MLP 输出。目标为进入触觉编码器之前、已经归一化的当前帧
左右手 marker，按左手、右手顺序展平拼接。输出维度从两手输入特征形状推导，
UniVTAC 为 504 维，隐藏层宽度沿用 `tactile_reconstruction_hidden_dim`。
使用全部触觉维度上的 MSE，替代动作/CFG loss；编码器和目标均停止梯度。
该训练分支跳过 VLM/FM forward，直接检验触觉编码器及 TCN 的信息保留。
当前逻辑替换了此前的 `最终 h_T → TCN embedding` 重建，其 loss 数值不可直接比较。
该模式与 lambda gate、PEFT 互斥；重建头用于训练和离线评估，推理动作路径不使用它。
