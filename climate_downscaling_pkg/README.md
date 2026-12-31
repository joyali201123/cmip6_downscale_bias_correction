# Climate Downscaling 0.1.0

用于中国区域或全国规则经纬网的 Python 包。默认保留工作区四个脚本中的逐日核心算法。输入原始 GCM 与历史参考资料，未来情景直接读取原始 GCM。无需预先订正的未来产品。

## 快速开始

在当前文件夹打开 PowerShell。当前环境可直接从源码运行，以下命令不需要先安装包。

```powershell
python -B -m climate_downscaling --help
python -B -m unittest discover -s tests -v
python -B -m examples.demo demo_second_run
```

demo_output 是已生成的合成演示，不能用于气候结论。每次运行请选用新的输出目录。安装到其他 Python 3.10+ 环境时，可运行 `python -m pip install .` 或安装 dist 下的 wheel。没有更改当前电脑的 Python 环境。

## 处理自己的数据

按 examples 下四种变量的 JSON 模板修改路径，运行 `python -B -m climate_downscaling examples/tas.json`。所有相对路径按 JSON 所在目录解释。一个配置对应一个模式、一个成员、一个变量，可列多个 SSP。也可在 Python 中调用。

```python
from climate_downscaling import run

out = run(dict(
    variable="tas",
    historical={"files":"hist.nc","years":[1981,2014]},
    reference={"files":"era5_daily.nc","name":"t2m","years":[1981,2014]},
    future={"ssp245":["ssp245_part1.nc","ssp245_part2.nc"]},
    bbox=[73,17,136,54], tile=12, output="tas_run01",
))
```

- 输入为按时间排序的逐日 NetCDF，每个数据变量仅有 time、lat、lon 三个维度，支持 valid_time、latitude、longitude 和维度换序。多文件用列表，日期不能重叠或跳日。文件需有 CF 时间单位。同一序列网格和日历须一致。可用 years 指定起止年，含两端。
- 训练用的历史 GCM 与参考资料需要覆盖相同的完整年份。不同序列可用不同的 CF 日历。程序按各自日历的月分组，保留模式日期，不人为补闰日。未来至少按完整月提供。逐小时或三小时数据应先按一致的日界聚合，不能把累积量当瞬时量。examples/check_local_rsds.py 仅演示本地特定 1980 文件的聚合和插值。
- 目标经纬度取参考资料中 bbox 内的格点中心，顺序为西、南、东、北。0.25° 输出需要 0.25° 参考网格。省略 bbox 时取整个参考范围。支持单调升降序的规则直角经纬网，两个源轴均至少有两个节点。请统一经度表示。原始模式文件需覆盖边界及插值邻点，避免将模式文件提前裁切过小。当前不处理跨日界线或曲线网格。
- 填入可选 mask 文件路径时，文件需有 mask(lat, lon)，坐标与裁剪后的目标网格完全一致，正数为保留区。区域年度因子只使用保留区，输出区外填缺测。输入仍需包含整个矩形范围内有效数据及邻点，缺测会报错。未提供 mask 时为矩形范围，不代表国界。
- 如果变量名不同，用 name 指定原名。优先读取 units 属性，也可通过 units 配置明确覆盖。tas 接受 K 或 degC，输出 degC。pr 接受 kg m-2 s-1、日累计 m 或 mm，输出 mm day-1。rsds 接受 W m-2 或日累计 J m-2，输出 W m-2。sfcWind 接受 m s-1。非温度场对负值取零。ERA5 的降水或辐射需先确认累计时段，风速需预先计算标量风速。
- tile 表示空间方块边长，按 366 日读取源数据，每个方块仍持有整段日值。长时期建议从 8 或 12 开始，降水逐格计算较慢。磁盘空间需同时容纳原始插值及订正结果。程序禁止覆盖已有输出目录。中断后请检查 status 并选新目录重跑。
- 输入历史窗口也作为拟合期。历史偏差指标是样本内诊断。做留出验证时，将留出段原始 GCM 当作一个 future 项输入，另用未参与拟合的参考资料比较分布。不要以自由运行模式的逐日同步误差作为唯一指标。

## 方法和变动

| 变量 | 保留的计算 | 可选项及注意事项 |
|---|---|---|
| tas | 月偏移、月内异常排序过原点回归、逐日插值 C 和 B | 当前只处理日均温，不推算真实最高最低温 |
| pr | 干月、去毛毛雨、湿日归一化经验映射、按月恢复目标总量 | options.rain_cap 默认 400 mm/day。上限无法兼顾总量时记录最大误差。不新增湿日 |
| rsds | 月乘法、归一化经验映射、月均值恢复 | 保留 0–1420 范围，另计经验季节包络超限天数，不据此改值 |
| sfcWind | 同一套月乘法和归一化经验映射 | 保留 0–75 m/s 范围 |

共同使用双线性插值。原降水脚本中的最近邻边界填充改为越界报错。网格对齐不保证面积守恒。该包不实现 MBCnSD，也不是 ISIMIP3BASD 的复刻。

风、辐射的 options.tail 默认为 constant。选 linear 时仅对上端做经验线性外推，取最后最多六个不同节点的割线，斜率裁到 0–3。这是实验设置，须用留出数据检查。历史阶段默认 trend_scope 为 regional，保留 11 年平滑、余弦纬度加权的区域年因子、空间气候态恢复及未来固定衔接系数。适用于等间隔经纬网，至少 6 个完整历史年，anchor 默认 [2005,2014] 且须与历史期相交。全国使用前建议另跑 none 对照。其他变量仅支持 none。区域调整及限幅可能改变此前恢复的月均值。

## 文件与接口

- historical.nc 和各情景 nc 含原始插值场（变量名加 _raw）与订正场。status 为 complete 表示成功。run.json 保存配置。
- raw_bias 与 corrected_bias 为全时段各格点 P01/P05/P50/P95/P99 相对参考的分位数差。delta_error 为订正后未来减历史的变化量减去原始变化量，以变量原单位表示，包含降水零值。只作诊断。pr 的 max_monthly_residual_mm 为全计算矩形的最大月总量残差。rsds 的 above_envelope_days 用各自时期多年同月日最大值做循环 31 日滑动最大和滑动平均，属于统计诊断。
- save_params 为 true 时每块生成 base_行起点_列起点.npz，含基础订正参数。风及辐射区域后处理的 trend_factors、spatial_scale、anchor_factor 单独保存在 historical.nc 中。
- 已经对齐的数组可用 `Corrector("tas").fit(x, time, obs, obs_time).transform(future, future_time)`。数组形状为 (日, 纬度, 经度)，须先统一至输出单位；日期可用 pandas.DatetimeIndex 或 cftime。参数可用 save 和 Corrector.load 持久化。数组接口不执行区域后处理。
- 可选小时接口 `from climate_downscaling.temporal import hourly_analog`。调用 `profiles, index = hourly_analog(daily, months, history, historical_months)`。daily 是各变量的 (天数,) 数组字典，history 是相同键的 (历史天数,24) 实测小时数组字典。月份向量为 1–12。单点按同月标准化距离匹配共同相似日，温度平移，风和辐射按日均比例调整，降水按日总量分配。返回每变量 (天数,24) 和从零开始的相似日索引。没有合适干湿日时报错。它是独立的单点实验接口，未集成全国小时输出、跨日连续性或空间联合约束。日值守恒不代表小时极值已验证。

## 追溯

SOURCE_SHA256.txt 记录工作区的原始脚本。用 `python -B -m tests.compare_original "原始脚本目录"` 对照可信的同版本原函数。测试使用固定随机种子，检验四个逐日基础算法和风、辐射的区域趋势因子计算。全链路与原始真实数据的独立科研验证仍需匹配的 GCM 和参考资料。

方法参考 [Hempel et al. 2013](https://doi.org/10.5194/esd-4-219-2013)、[Lange 2019](https://doi.org/10.5194/gmd-12-3055-2019) 和 [Zabel & Poschlod 2023](https://doi.org/10.5194/gmd-16-5383-2023)。使用自有代码和独立实现，无需下载第三方未来气候产品。
