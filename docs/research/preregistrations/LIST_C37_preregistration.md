# LIST_C37 登记：只供展示的晚间名单

**状态：REGISTERED**（登记于 2027-01-02 14:40 北京时间，程序所在的提交 `eec16d9e95fb12ed49c26f430fee2e57e2fe14ec`；须在第一个晚上 2027-01-04 22:00 以前推送）。由不知道任何一轮裁决的独立统计审计撰写，另一名复核。本文件不写裁决；裁决是哪一种，内容都一样。带 * 的是撰写人的选择。

1. **是什么。** 每个信号日晚上，用 ALPHA_C37 已有的模型给当晚可选的股票排序，展示 250 只名单、得分、四个名次与各组贡献，只供项目所有者看模型怎样排序。裁决写入台账之后才展示。它不是研究：没有假设，不作检验，不计试验数。
2. **不得用来**买卖、下单或动用资金；挑选或修改模型、公式、权重、限制与日子；支持、反驳或改写任何一轮的裁决。
3. **永不计算价值。** 任何人、任何程序，现在和以后，都不计算这些名单、其中的股票或当晚的得分在信号日之后的涨跌、净值、成本、胜率，也不与任何指数、对照或别的名单比。ALPHA_F37 登记以后也不补算。可以报告的只有：覆盖率、缺了什么、换了几只、哪几晚没有名单或作废、模型学到哪一天。
4. **模型**是测试年 2025 的那一个，标签止于 2024-12-04，照登记的程序重做一次、2025 年的得分逐位核对相同之后存下，它的 `manifest.json` 的 sha256 为 `22b62b1aac9056aa8c9bc009bc77198204b344231731d91ac5f5d3d4829ec3d0`；照补充（五）重算的 2025 年逐日得分存在它旁边，那份 `manifest.json` 的 sha256 为 `c656742d54ccbc8c8fd1fbd88b2377a2f07acfdb3387c527cc5695b0485a123b`；此后都不改，不重新拟合。ALPHA_C37 §12 规则（2）所说截止 2025-08-29 的模型，本登记既不拟合，也不使用。
5. **规则**就是 ALPHA_C37 §12 的四条规则、对日期的更正、补充（一）至（五）、2027-01-02 的说明，以及以后照补充（四）第（11）条补写的；本文件不另立规则，有出入的以那里为准。2027-01-04 只取数与核对，不打分；2025-08-29 以后的日子，试算也不用真实的模型。第一个信号日是 2027-01-07。
6. **可以读哪些行情。** 项目所有者 2027-01-02 同意（原文：问 “May the model read prices from September 2025 on, only to compute its daily inputs?”，答 “Yes, allow it”）：2025-08-29 以后的行情，隔离窗（至 2026-05-18）与 FRESH 窗（2026-05-19 起）都在内，可以读来算当晚的指标；不算任何股票后来涨了还是跌了，也不用这些数据改模型。只给下面的程序，照 GOVERNANCE §1 开放，每次读取都留记录（取数与比对记在输出旁的 `access_log.jsonl` 或 `<报告名>.access.jsonl`；每一晚的原始表与输入各有 `manifest.json`，写明读过的文件与 sha256、时间和程序（提交或 sha256）；不写进盲测的访问记录）：
   - 取数、建表与来源比对（文件与 sha256 见第 9 条）：读各来源的原表、日线、分钟线与收盘快照；只算行数、覆盖、两处来源是否相符，以及当晚的各列。
   - 打分与名单（文件与 sha256 见第 9 条）：读上面做成的表，只到信号日 22:00 已经公开的；只算宇宙、限制、得分、名单与贡献。
   - 页面（文件与 sha256 见第 9 条）：只读名单与说明，不读行情。
   - 两方照规则查明、补进或复核某一处时：只读所查的股票与日子，用的程序与读过的范围逐次记下，同样受下面一段的限制。

   回看到当晚为止的涨跌是指标的一部分，可以算。都不得：做标签；把某一天的行情与更早的名单或得分放在一起（取“已持有”与数换了几只除外）；算指标、得分或模型与其后收益的关系；拟合、挑选或比较模型；把行情交给别的程序。违反的立即写进记录，这段日子从此不得再作最后检验。登记以前为取数与比对已经读过的，如实写明：2025-09-01 至 2026-12-31 的日线、2026-12-22 起的收盘快照、分钟线（合集至 2026-08-07，补缺段至 12-21，自采 12-21 至 12-31）、资金流与两融、复权与分红页，做成试用的原始表；为核对来源，逐行比过收盘快照与续接面板的价格（只写出计数），逐项比过 2026-12-21 一天的 27 个分钟统计量；2026-12-28 至 12-31 四个交易日的原始表由定稿的程序做成，此前几版试做过的已删；2026-12-31 一晚演练四次、私下试走一次，都只到“能不能打分”为止，没有打分；2027-01-02 实读资金流各表，整张重读申万行业表，重读全部股票的复权与分红页。其间算过的收益：只有各表各列本身要用的、回看到当天为止的变动；没有算过任何名单、得分或指标在其后的收益。工作站首页另外展示这段日子的指数、行业与涨跌家数，与本模型无关。
7. **放在哪里，谁不可以看。** 名单与只追加的记录在 `runtime/paper/hybrid_evening/`，当晚的原始表与输入在 `runtime/data/u0/hybrid_evening/`。在 ALPHA_C38 的裁决写入台账以前，编写、审阅与审计 ALPHA_C38 的人和智能体不得看名单、记录、当晚的输入与展示它们的页面；这些也不放进公开仓库。本文件可以给他们看。
8. **怎样结束**，以先到的为准：ALPHA_F37 登记生效（状态为“已登记”，只登记拟合时不算）；ALPHA_C37 停下、BLOCKED、被撤回或作废（当天撤下全部名单）；项目所有者书面决定；2027-12-31*（要继续须另行登记）。结束以后不再出名单，也不再为它读 2025-08-29 以后的行情；以前的名单留档，仍然永不计算价值。

9. **程序与 sha256**（登记时；以后改了程序的，在修订记录写明新的 sha256、理由与两方审阅；每一晚用到的其余程序，研究自己的也在内，由当晚输入的 `manifest.json` 逐个写明 sha256）：

   - 取数、建表与来源比对：`scripts/hybrid_tonight.py` `247944a75a3093690ae9219a2f5f3216f2e91b593ce13de6bedcfe6380d64372`；`scripts/hybrid_later_tables.py` `0ed4bd26091df10e7c65ccb35be1c4bfa96b14467da6f3069f274efc046c177a`；`scripts/u0_flow_tables.py` `744495104543bef1753477efdc74cf1c6936564c4f0386c93468c365a95de92b`；`scripts/u0_minute_bars.py` `dc93d6e9ee5d25199a0c5b171e80b50b0d1d1a860646fba37fa613d23b670866`；`scripts/u0_eod_snapshot.py` `89d2fba9b761486a9c5b9d3c497a698bec23273e1969e4dfd4509752040cef2a`；`scripts/u0_pit_intervals.py` `34a2390c26bfaf2887031cf16ccad2ac30561e501fde2ca05ebf43fc75004c16`；`src/quantagent/data/ashare/later_tables.py` `c81de6273c2c85fcf67a1acc2705ab450feabff5199710b43ace8bb7fd4d0498`；`src/quantagent/data/ashare/flow_tables.py` `eadb14b74eec5fe77430301c8626e4370cece628fe35ecb58bacecce42bd3d74`；`src/quantagent/data/ashare/minute_bars.py` `ba7d8e7298778667e53388881d5b105120d398686c613518082b3df470234e1a`；`src/quantagent/data/ashare/datacenter.py` `4e4e1d3ed066418bef97c9e850f666b4ff5c82887022c83df6e85361829716d6`
   - 打分与名单：`scripts/hybrid_evening.py` `6e7931087f9024e3c8bceeb3e94640cd866019f9368dbfe468612d7554ee1152`；`src/quantagent/research/hybrid_evening.py` `b0a928c8aa06bf51dbcda4167445f3b884ebdc23ef7041dffd1afe9d6972e03e`；`src/quantagent/research/hybrid_evening_tables.py` `53db76c88e32f58105b142c5fe76f7092e41c0ac3f631f84c577b350915d8507`；`src/quantagent/research/hybrid_evening_rules.py` `7a86f424dc9f2d761d135e8a13e1455f80af938300c4946128b4def30d30caae`；`src/quantagent/research/hybrid_evening_list.py` `7fbac97fa97124c7a4b76f7398ce27fe23c1a665e01c8c3201400bfbe49bb4dd`；`src/quantagent/research/hybrid_evening_formulas.py` `c83d277f4fc88364bf7a14725fd2e9463f0a910f477b201866ced1473641b682`；`src/quantagent/research/hybrid_evening_card.py` `b6651ba6c0bebd4577698f0768875ad79ba2d7822e8b8760a57161d3a2c21cc9`；`configs/hybrid_evening.json` `086c6deaf6288f72cd9e7eb7978fcb0efbc5b1d97fbad251e4f32a5b5d770906`；`configs/hybrid_evening_model.json` `b16cf091ab1ca0dbbd6c275ac3697c32dd99b2e3c4742c1668d9e0f2404c630b`；`configs/hybrid_evening_reference.json` `56871b3e5f7311c288ce21e15567992f16c0c56e514930c2c8e3a18ade5b1514`
   - 页面：`services/quant_api/adapters/evening_list.py` `1bcb27577c1ce4fc46406bd43d481cc1d9b91e6452f88c89627178432b45dce8`；`apps/quant-ui/src/vnext/factors/EveningList.tsx` `d5318eefd63477e8126a12ebaae5cb977fc3ac6608b256782d00a43e4bd0cc88`；`apps/quant-ui/src/vnext/factors/eveningState.ts` `eae4dcd2d7da8b8103d909190f850bb6a9a7b116ee776bdc72c97801ac327b9a`；`apps/quant-ui/src/vnext/factors/ruleFour.ts` `88be7ee050b2e9830fa6d16dbe39fa844d949fef3854c55d5e12689dd598b8ef`

修订记录（第一个晚上以后只补记事实）：

- 2027-01-02：登记。
- 2027-01-03：`scripts/u0_pit_intervals.py` `8f4414e5d33ce69fd914a876377354b79941f8b88f2a6941a653ca6c80cc3cb3`，随巨潮的下载限速一起并入。理由：一个交易所的终止上市名单没有应答时，另一个照样问；没有应答的一方保留上次的行，并写明两边各在什么时候读到，以较早的为准，所以只读到一半的名单不算当天读过。改动所在分支的审阅者与晚间命令的审阅者都同意（2027-01-02）。规则与打分不变。
