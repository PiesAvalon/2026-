# “法护数权”社会实践 · 问卷数据与量化分析

南京大学 2026 年暑期社会实践，研究主题为全国高校大学生数字法治素养现状与分层提升路径。本仓库对应团队结项报告第 4.2 节，由葛家韬负责问卷数据处理与统计分析。

## 公开数据

[下载脱敏问卷 CSV](data/survey_public.csv) · [查看变量定义和编码](analysis/common.py) · [查看校验与脱敏脚本](tools/public_data.py)

问卷第 1 题记录发放问卷的调研人员。根据问卷平台统计表，选项 **9** 对应葛家韬，共 **105 份**。CSV 保留原表的 183 列和 974 个数据行，行序已随机打乱。星号 `*` 表示未公开，不能当作 0 或有效作答。

| 记录 | 公开范围 |
| --- | --- |
| 第 1 题为 9 的 105 份 | 保留第 1 题编码、第 14–33 题和第 35–51 题的原始数值编码 |
| 其他 869 份 | 每一格均为 `*`，不保留任何答案 |

所有记录均遮盖原序号、提交时间、作答时长、来源、来源详情、IP、第 2–13 题的背景资料、第 34 题的敏感行为信息和第 52 题的自由文本。列名沿用分析脚本中的英文变量名。不要尝试将答卷与个人身份关联。

### 运行公开数据示例

在仓库根目录运行以下命令，仅需 Python 3.10 或更新版本的标准库。

```bash
python tools/public_data.py
```

脚本检查各行的列数、调研员编码、占位范围和保留数量，再统计注意力题和算法推荐操作认知。公开的 105 份答卷中，44 份自报知道如何关闭算法推荐（41.90%）。此比例仅描述这一组答卷，不能外推至完整样本。

## 完整研究的处理流程

原研究共收到 974 份完整提交，其中 829 份通过注意力题，806 份进一步满足作答时长不少于 120 秒且 46 道量表题未全部同值的条件。公开 CSV 已遮盖其他调研员的答卷和部分筛选字段，**无法用它复现完整样本结果**。

下列脚本保留原研究的处理逻辑。[common.py](analysis/common.py) 定义字段顺序、编码、量表和通用函数。

| 顺序 | 脚本 | 工作内容 |
| --- | --- | --- |
| 00 | [清洗](analysis/00_clean_data.py) | 核对原表，筛选样本，反向计分，生成变量字典和质量审计表 |
| 01 | [测量与描述统计](analysis/01_measurement_and_descriptives.py) | 检验量表信度、因子结构，计算描述统计与相关性 |
| 02 | [模型与稳健性](analysis/02_models_and_robustness.py) | 估计回归模型，比较控制变量和样本筛选规则 |
| 03 | [图形](analysis/03_figures.py) | 绘制认同与实践差距、测量结构、课程关联及稳健性等图形 |
| 04 | [表格](analysis/04_publication_tables.py) | 汇总样本特征、测量结果、模型结果及稳健性检验 |
| 05 | [分组差异](analysis/05_group_differences.py) | 比较群体差异，校正多重检验并绘图 |

### 仅供持有授权原件者在本地运行

原环境为 Python 3.13。用虚拟环境安装 [依赖](requirements.txt)，绘图时需配置可用的中文字体。完整分析需要问卷平台导出的原始 Excel 和统计表 Word 文件，两者均未上传。将这两个文件置于本地仓库根目录，保留原始文件名 `372658699_*问卷_*.xlsx` 和 `372658699_statics.docx`。

```bash
python -m pip install -r requirements.txt
python analysis/00_clean_data.py
python analysis/01_measurement_and_descriptives.py
python analysis/02_models_and_robustness.py
python analysis/03_figures.py
python analysis/04_publication_tables.py
python analysis/05_group_differences.py
```

如只需重建公开版，可将两个原件留在仓库外，运行 `python tools/public_data.py --rebuild /path/to/private-directory`。脚本会核对第一题选项与各组人数，重新随机排序并覆盖公开 CSV。

原件、清洗后的个体记录和中间结果均应留在受控环境内。提交变更前请检查暂存区，避免误传受限数据。
