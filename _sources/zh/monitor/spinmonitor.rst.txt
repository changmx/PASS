极化监视器（SpinMonitor）
=========================

``SpinMonitor`` 在指定位置记录各束团存活粒子的平均极化矢量，也可保存
指定粒子的自旋演化历史。使用前须按 :doc:`../spin_tracking` 启用粒子自旋追踪。

配置示例
--------

监视器可放在注入面（``S = 0``）或传输元件出口。同一位置的传输命令应先于监视器
执行，显式指定 ``Order`` 时也要保证这一顺序。在元件入口观测时，使用前一传输元件
的出口或注入面。在空段末端观测时，请补上相应的漂移。元件内部的积分切片不会
执行外部监视器，预检将拒绝位于未拆分厚元件内部或传输尚未到达的观测位置。
从注入面到监视器的路径应连续。每个传输元件的出口位置与累计传输长度之差的
绝对值应不超过 :math:`10^{-6}` m。监视器与对应出口必须位于
:math:`10^{-10}` m 排序网格的同一位置。

.. code-block:: python

   from PASS.para.schema.monitors import SpinMonitorItem
   from PASS.para.schema.sequence import Sequence

   sequence = Sequence()
   sequence.add("spin_end", SpinMonitorItem(
       s=2.0, sample_every_turns=1, particle_ids=[1, 2, 3, 4],
   ))

在 JSON 的 ``Sequence`` 对象内对应的配置为：

.. code-block:: json

   "spin_end": {
       "S (m)": 2.0,
       "Command": "SpinMonitor",
       "Sample every (turns)": 1,
       "Particle IDs": [1, 2, 3, 4]
   }

.. list-table::
   :header-rows: 1
   :widths: 23 25 12 40

   * - Python 字段
     - JSON 键
     - 默认值
     - 说明
   * - ``s``
     - ``S (m)``
     - 必填
     - 监视器在束线中的纵向位置。
   * - ``command``
     - ``Command``
     - ``SpinMonitor``
     - 命令类型。
   * - ``order``
     - ``Order``
     - ``null``
     - 可选的同位置命令执行顺序。
   * - ``sample_every_turns``
     - ``Sample every (turns)``
     - 1
     - 正整数；圈号从 0 开始，按该间隔采样。
   * - ``particle_ids``
     - ``Particle IDs``
     - ``[]``
     - 指定正整数粒子编号（最多 4096 项）。空列表不输出单粒子历史。

粒子编号重复或超出本束流的宏粒子总数时，预检会发出警告。
每次采样只记录每个选中的存活粒子一次，超出分配范围的编号没有相应的粒子记录。
记录顺序与采样时各束团内粒子的存储顺序一致。使用 GPU 时，监视器在显卡上计算
束团统计量并按编号筛选粒子，只将统计结果与选中的存活粒子记录传回主机输出。

输出文件
--------

与其他统计监视器不同，本监视器在运行目录的 ``particle/spin/`` 子目录
输出 CSV 文件。文件名包含运行时刻、束流编号、监视器名称和 s 位置，使用
``*_spin_bunch.csv`` 保存束团统计量；指定粒子编号后还生成
``*_spin_particles.csv``。每个监视器的文件汇集采样束团，
通过 ``bunch_harmonic_id`` 区分各束团；每次采样后写入磁盘。

束团统计 CSV 输出列：

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - 列名
     - 说明
   * - ``turn``、``s_m``、``bunch_harmonic_id``
     - 从 0 开始的圈号、监视器位置（m）、束团谐波编号。
   * - ``live_macroparticles``、``live_real_particles``
     - 存活宏粒子数及相应真实粒子权重总和。
   * - ``Sx_mean``、``Sy_mean``、``Ss_mean``
     - 存活粒子的局部平均自旋矢量。
   * - ``polarization``
     - 平均自旋矢量的模长。
   * - ``spin_norm_mean``
     - 单粒子自旋模长的平均值。
   * - ``spin_norm_max_error``
     - 单粒子自旋模长相对初始模长的最大绝对误差。
   * - ``reference_gamma``、``anomaly_G``
     - 参考粒子相对论因子及反常磁矩参数。

单粒子 CSV 输出 ``turn``、``s_m``、``bunch_harmonic_id``、
``particle_id``、``Sx``、``Sy``、``Ss``、``gamma`` 和
``arrival_time_s``。仅记录指定编号且当前存活的粒子，最后一列为实际绝对
到达时间（s）。粒子发生损失或束团重组时，其身份编号保持不变。

对有存活粒子的束团，PASS 使用束团内等权宏粒子，平均自旋矢量为
:math:`\langle\mathbf S\rangle=(1/N_\mathrm{live})\sum_{i\in\mathrm{live}}\mathbf S_i`。
束团极化率定义为 :math:`P=\lVert\langle\mathbf S\rangle\rVert`，
与单粒子自旋模长均值 :math:`\langle\lVert\mathbf S_i\rVert\rangle`
及带符号的竖直分量 ``Sy_mean`` 不同。
无存活粒子的束团存活数为 0，自旋统计量为 NaN。
分析极化率变化时还应核对传输效率与粒子编号，因为粒子损失可能改变
存活粒子的平均极化率。
