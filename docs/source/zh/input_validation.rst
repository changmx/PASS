JSON 输入文件检测
=================

输入校验
------------

在 **配置 → 执行序列** 中点击 **校验**，检查当前完整 JSON，包含全部命令、
命名资源和输入数据表。检测前先提交属性表单和源码修改；JSON 语法错误不会替换
当前配置，而是在源码中定位行列。全面检测在工作线程中执行，不生成粒子、
不构造泊松矩阵、不启动跟踪，也不创建仿真输出目录。

报告逐项显示 **错误**、**警告**、精确 JSON 路径、原因和稳定的规则编号。
可以按级别筛选，双击打开对应命令、束团或空间电荷资源，也可以复制或导出报告。
导出文件为普通 UTF-8 JSON，包含 ``valid``、``errors``、``warnings``、
``commands``、``checked_files`` 和 ``diagnostics``。路径采用 JSON Pointer 转义，
命令名称含标点时也能正确定位。

**错误会阻止运行。** 警告说明合法但可能不符合预期的行为，例如保存范围被裁剪、
文件或资源未启用、RF 表耗尽后沿用最后一行，以及监视器缓冲区较大。
警告不会阻止运行。关闭的配置内容也会检查：
已声明的参数不合法仍为错误；未启用功能所对应的文件缺失或内容不合法则为警告。

编辑过程中显示的是 **参数预检**，不会读取文件内容。
修改后，之前的全面检测状态会更新为参数预检；再次点击校验可获得最新完整报告。
运行前会重新检查所选的全部输入。双束流输入的圈数、后端、精度、GPU 设置和
Timing 必须一致，因为引擎共享这些设置。直接调用 ``PASS.main.main`` 也会在
初始化之前执行同一套全面检测。
默认运行流程随后复制输入依赖并生成运行快照，再校验快照后初始化跟踪。
快照目录在这一步运行准备中创建；单独校验仍不创建仿真输出。
具体流程见 :doc:`input_generation` 和 :doc:`project_files`。

检测范围
--------

双输入束束检查包含共享开关、精确配置 ID、固定配对、源方法、显式 Slicer 依赖、
交叉角坐标区间和相同的 IP 访问次序。同一位置只要使用整数 ``Order``，
该位置全部命令都必须提供互不重复的 Order。详见 :doc:`beam_beam`。

* JSON 语法、对象根节点、重复键（包括大小写冲突）、有限数值、严格的数值/布尔/
  列表类型、未知参数和引擎必需字段。请使用当前导出的 schema 别名和 Command
  拼写；旧名称、Python 属性名和可被强制转换的字符串均不接受。
* 全局粒子种类、非零电荷、正的周长及过渡 gamma、圈数、后端、粒子精度、
  Timing 和 GPU 设备编号。
  不再提供公开参考时钟表；检查 RF 时间域与频率，嵌套错误可定位到 RF 时间表或
  WakeField 求解组、分量字段。自动设计轨迹必须保持物理上有效的参考能量。
* ``Sequence.injection`` 且 :math:`S=0`、连续束团编号、分组数和唯一谐波 ID、
  正的动能、粒子数量、发射度、Twiss 参数、分布类型和动量/动能偏移互斥关系。
  同一束流的非空束团必须具有相同的“真实粒子数 / 宏粒子数”，空束团继承此固定权重。
  RF 谐波仍独立于 束团分组数，不要求相等或整数倍。
* 启用的 RFCavity、薄磁铁或薄激励元件位于未拆分的厚元件内部，或排在到达同一出口的
  传输之前时，普通轨道跟踪预检发出警告，开启自旋跟踪时则报错。应在踢的位置拆分传输，
  或用 ``Order`` 指定先执行到达该处的元件。PASS 不会自动拆分元件或调整其先后关系。
* 启用 :doc:`spin_tracking` 时检查自旋配置、粒子种类与反常磁矩、元件及后端兼容性。
  只允许输入一束流，其中可以有多个束团。预检会确认 :doc:`monitor/spinmonitor`
  在传输已到达的截面采样，并对重复或超出范围的粒子编号发出警告。
  包括 RF 腔在内的薄踢同样需要位于传输已到达的截面。
  从注入面到这些采样点，每个传输元件的出口位置与累计传输长度之差的绝对值
  应不超过 :math:`10^{-6}` m。命令排序以及采样点与出口的匹配仍按
  :math:`10^{-10}` m 的位置网格进行。
  螺线管固定物理场输入必须互斥且元件长度为正。GPU 上启用自旋追踪或指定螺线管
  固定物理场时，要求螺线管只有均匀轴向场、无安装偏差、无元件内部空间电荷。
* 手动粒子的行形状和动量定义域。注入窗口为 ``T``、间隔为 ``I`` 时，
  注入次数为 :math:`M=\lceil T/I\rceil`，首次注入数量为
  :math:`\lfloor N/M\rfloor + N\bmod M`。手动坐标替换首次注入块内的粒子。
  还会报告在运行结束前无法完成的注入计划。
* 全部已注册元件、排序/重组命令和监视器：位置、长度、点操作长度要求、
  积分器/模型、多极系数、孔径尺寸和多边形自交、RF 接受范围、Exciter 的两种
  频率输入及调制分母、正的光学 beta、注入未结束时发生重组，以及监视器圈数窗口。
* Slicer 模型、显式范围、同名切片集配置冲突、空间电荷引用，以及按位置容差、
  命令优先级和稳定插入次序确定的实际执行顺序。SC 之前必须先执行 Slicer；
  若中间的 SortBunch/ReorganizeBunch 使切片结果失效，则必须重新执行 Slicer。
* 显式及元件内部 SC：方法/求解器/分布模型组合、成对网格范围、网格尺寸、
  孔径包含关系、DST 的完整矩形边界、Dirichlet 孔径内有效网格节点、
  解析方法不支持保存电势、计算后端兼容性，以及内部 SC 的厚元件要求。
  覆盖检查复用跟踪阶段的周期区间算法，遵循 ``Coverage check`` 和 ``Coverage mode``。
* 分布表格（HDF5 或 TFS）、RF 和偏移 TFS 文件：存在性、解析、必需列、数值列类型、有限数据、
  分布行数和动量定义域、RF 正整数谐波、偏移时间严格递增以及圈数为整数。
  同一输入中的共享文件只读取一次。相对路径在校验和执行时都以 JSON 所在目录为基准；
  JSON 接受带 BOM 的 UTF-8 编码。

四极、六极、八极和多极铁支持归一化强度 ramping。启用后会检查文件的物理
``TIME``、有限强度列、支持的阶数、重复分量，以及非积分强度要求的正长度；
见 :doc:`element/magnet_ramping`。其他磁铁启用 ramping 仍然报错。
旧 BeamBeam 命令不可用；已实现的 RFCavity RF 数据表继续支持。
ElSeparator 必须在有限的 ``V (V)`` 与 ``VL (V m)`` 中恰好提供一个，
并提供正的间隙和有限隔板位置。零强度合法，非零 V 要求正长度，VL 也支持零长度薄冲量。
几何参数须按 :doc:`element/elseparator` 的接口显式填写。

静态检测无法证明长期束流稳定性，也无法预先保证随跟踪变化的粒子状态。
例如粒子可能在后续运行中超出 PIC 网格，quasi-frozen 束流可能退化，
RF 跟踪也可能改变参考能量，因此运行时检查仍然保留。
GPU 驱动、实际可用内存、文件系统权限及数值收敛还取决于执行环境。
大缓冲区警告只是估算，不代表资源预留；匹配分布检查建立 RF 稳定性的必要条件，
采样及收敛仍须通过实际运行验证。

命令行与 Python
---------------

不需要安装 Qt 或打开 GUI：

.. code-block:: console

   python -m PASS.validation beam.json
   python -m PASS.validation beam0.json beam1.json --report validation-report.json

无错误时退出码为 ``0``，存在警告仍为 ``0``；检测失败时为 ``1``。
``--report`` 只写入指定的报告文件，不创建仿真输出。

.. code-block:: python

   import json
   from pathlib import Path

   from PASS.validation import validate_file, validate_input

   report = validate_file("beam.json")
   for issue in report.diagnostics:
       print(issue.severity, issue.code, issue.pointer, issue.message)
   if not report.ok:
       raise ValueError(report.text())

   # 对编辑器中的字典进行参数预检：
   input_path = Path("beam.json").resolve()
   data = json.loads(input_path.read_text(encoding="utf-8-sig"))
   report = validate_input(data, base_dir=input_path.parent, check_files=False)

检测不会修改传入的字典，也不会重写输入文件。
