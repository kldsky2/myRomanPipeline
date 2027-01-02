# Roman WFI daily reports · 服务器使用说明

通过 `roman.py archive` 调用。不带参数默认查询上一个完整 UTC 日。按日筛选 PID 或读取离线清单时，日期写在参数前；不写日期的 `--pid` 和 `--manifest` 分别进入项目查询和产品预览。日期查询只读元数据，不下载 L1–L4。基础环境 Python 3.10+，需要 `requests numpy astropy astropy-healpix matplotlib beautifulsoup4`。直接使用 Nexus 的科学环境，先执行以下离线检查。所有命令在 Git 仓库根目录（分支 `v0.9-daily`）或解压后的 `myRomanPipeline_daily` 目录运行。

```bash
python -B daily_check.py
python -B roman.py archive 2026-12-20 -h
```

## 1. 服务器首次联网核验（由用户运行）

执行 `python -B daily_check.py --online 2026-12-20` 可自动先跑离线测试，再分别调用下面两条命令。二选一，不必重复执行。

```bash
python -B roman.py archive 2026-12-20 --source wfi --out Daily_test
python -B roman.py archive 2026-12-20 --source caom --out Daily_test
```

两个索引分别输出在不同 `Selection-*` 子目录。请分别核对 `run.json` 中的 source、raw_rows、rejected、missing_geometry、missing_seconds，抽查 Observations.csv 的项目、时间、探测器及足迹。两个索引覆盖不保证相同。若请求失败，请保留终端错误，不要发送登录信息或临时签名地址。服务端返回的实际日期语法、字段、分页仍需在服务器验收；不要将 HTTP 错误当作当天无曝光。

`WFI / REDUCED` 表示完整 WFI 校验失败后，以较少字段和明确 UTC 零点边界重新请求 WFI，仍按时间、探测器类别和分页复核；项目描述、PI 和版本等字段可能缺失。`CAOM INDEX` 表示指定 CAOM，只有自动切换才标 `CAOM / FALLBACK`。如需只复测 WFI，运行 `python -B roman.py archive 2026-12-20 --source wfi --out Daily_test`。`Index diagnostics` 仅显示本地校验项，不输出原始请求或服务器消息。

Nexus: `sort_by` echo differences alone are not fatal. A complete single page is checked for unique IDs and total count; a paginated result must also have increasing `fileSetName` order and consistent page boundaries. The reduced retry requests up to 5000 rows. This is a metadata search, not an S3 product listing.

## Offline explorer / 离线浏览

```bash
python roman.py archive --read Daily_test
python roman.py archive 2026-12-20 --read Daily_test --source caom --verbose
python roman.py archive --read Daily_test --pid 1054 --exposure 1
```

`--read` takes a daily root, selection directory or date directory. It reads saved CSVs and run.json without archive requests. Open the standalone `Explorer.html` in that directory; download just this HTML if notebook previews disable JavaScript. Each call replaces that view with the requested selection. Existing CSVs and history are unchanged. Different sources and selections stay separate. PID and exposure are display filters, not server-side restrictions. Numbers refer to the original Exposures.csv order starting at 1 per snapshot. The gap is between start times before display filtering, not necessarily the same sky field. Detector filters select exposures; detail shows the full recorded set. Missing metadata is not zero. Never share a view containing private metadata. New daily runs also write a view of the requested days under the printed output root.

## 2. 日常使用

```bash
python roman.py archive                        # 上一个完整 UTC 日
python roman.py archive 2026-12-20             # 不需要坐标或 PID
python roman.py archive 2026-12-01 2026-12-31  # 包含两端，按日写入
python roman.py archive 2026-12-01 2026-12-07 --filters F062 F158
python roman.py archive 2026-12-01 2026-12-07 --catalog targets.csv
python roman.py archive --history --catalog targets.csv
python roman.py archive --update               # 从昨天向前回查 14 个完整 UTC 日
```

自动模式先查 WFI 的曝光起始时间，排除 skycell；失败尝试 CAOM 的 t_min。只统计可解析的 WFI 探测器曝光，非航天器全部活动，不包含完整 CGI 工程日志。UTC 起始时刻按左闭右开分日，跨午夜只计一次；当天可能未完成。产品文件创建时间 `filedate` 与本次检查时间都不是精确归档发布日期。`--catalog` 接收一个或多个 UTF-8 CSV，第一行 `name,ra,dec`，坐标为 ICRS 十进制度；不主动上传源表。匹配是几何覆盖，不保证像素有效。没有匹配项并不等于没有源。

已有清单可离线回放：

```bash
python roman.py archive 2026-10-07 --manifest target.json --catalog targets.csv
```

只识别本程序校验通过的归档清单。局部清单、筛选条件及手动指定索引分别保存在独立子目录，`--history` 查看相应历史时请带相同筛选或清单路径。历史模式只读既有观测记录并重新生成统计文件。请使用专用输出目录，同一目录不要并发运行。`--catalog` 不改变观测历史范围，最近一份源表生成的 TargetHistory.csv 会替换上一份。

## 3. 读取报告

- `Daily/index.html`、`Days.csv`：按日期浏览。`YYYY-MM-DD/index.html` 是单日页面，另有 SkyMap、Timeline 的 PDF 和 PNG。全天图采用银河坐标，标记显示中心位置，视场过小或跨投影接缝时请以原始足迹为准。
- `Summary.csv`、`Programs.csv`：按日和按项目/滤光片统计。`Observations.csv` 是探测器级，`Exposures.csv` 按曝光编号去重。`visits` 不是独立天区数；`minimum_gap_s` 是不同曝光起点的最小正时间间隔，不是某一目标的采样周期。`known_seconds` 只累计可确定的曝光，全部未知时留空。
- `Footprints.ecsv`、`Matches.csv`：原始覆盖区域及几何匹配。支持局部 ICRS 多边形与圆，未识别的范围不推断。`Coverage.fits`：稀疏 HEALPix，ICRS，NESTED，NSIDE=4096，按网格中心计数，边界有误差。重复面积指被至少两个不同曝光覆盖的网格。
- `ObservationHistory/Roman_Observations.sqlite`：observations、snapshots、pixels、changes。记录候选行新增、消失、内容变化，不能只凭这些变化推断重新定标。`Roman_SkyCoverage.fits` 为累计地图，`RepeatedSky.csv` 为最常重复的前 1000 个网格，非独立天区数。`TargetHistory.csv` 按源统计去重后的覆盖次数和天数。
- 重跑只替换工具生成的日报，旧版保存在 `.previous`，长期运行须留意空间。空快照和降级结果不会清除已有非空或较高优先级历史。缺失时间、无法识别的记录会标记缺口；报告与历史不一定同步，检查 run.json 的 changes。网络失败不生成假空日报。批量任务遇错退出，已完成单日保留，重跑相同命令即可。不同来源的数据不直接相加。

## 4. 未来排程（独立于实际执行记录）

```bash
python roman.py archive --future
python roman.py archive --future --schedule plan.csv
python roman.py archive 2027-01-02 2027-01-08 --schedule schedule_example.csv
```

`--future` 默认试读 STScI Roman Program Information 页面和识别出的周计划表，未来七天从当前 UTC 日开始。自动发现仍待验证；不承诺官网存在固定格式机器接口。可指定 STScI HTTPS 表格地址或本地 CSV、JSON、HTML 表；动态网页和 PDF 需先转换为表格。最少需要 `pid,start`，UTC ISO 日期时间，可选 `end,band,target,visit,status,ra,dec`。示例是虚构的格式测试，不是官方计划。计划只写 `Planned/`，不纳入执行数据库。没有可识别的排程时明确报错。

## 5. 自动更新（默认未启用）

`python roman.py archive --update --out Daily` 适合服务器定时调用；建议先通过单日验证。以下为可选 crontab 模板，不自动安装。换成服务器绝对路径，时间以服务器时区为准。Nexus 会话关闭时未必持续运行，请使用平台批准的调度器。

```text
0 9 * * * cd /absolute/project && /absolute/env/bin/python /absolute/myRomanPipeline/roman.py archive --update --out Daily >> daily.log 2>&1
```

`--update` 不会自动发通知或触发科学文件下载。目录中的其他模块沿用原程序，本文只覆盖 archive 的日期模式。
