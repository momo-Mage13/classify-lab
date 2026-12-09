# -*- coding: utf-8 -*-
# 画图（只画图，不调用 plt.show()）
import numpy as np
from matplotlib import pyplot as plt


# 函数9：画迭代轮数与损失函数的关系图（与实验八相同）
# 输入：loss_list，Logistic_Regression() 返回的损失列表
# 输出：无
def draw_loss(loss_list):
    plt.plot(range(1, len(loss_list) + 1), loss_list)
    plt.xlabel('迭代轮数')
    plt.ylabel('损失函数值')
    plt.grid(alpha=0.3)


# 函数10：画散点和多条分类线
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；
#       w_list，多组参数，每组是 [w0, w1, w2]；label_list，每条分类线的图例文字
# 输出：无
def draw_lines(x, y, w_list, label_list):
    # 先画散点：不疲劳、疲劳用不同颜色和形状区分
    plt.scatter(x[y == 0][:, 0], x[y == 0][:, 1],
                c='blue', marker='o', s=30, label='不疲劳')
    plt.scatter(x[y == 1][:, 0], x[y == 1][:, 1],
                c='red', marker='x', s=40, label='疲劳')
    # 再画每条分类线：w0 + w1*x1 + w2*x2 = 0，x1 取 0～9
    x1 = np.linspace(0, 9, 200)
    for w, line_label in zip(w_list, label_list):
        x2 = -(w[0] + w[1] * x1) / w[2]
        plt.plot(x1, x2, linewidth=1.5, label=line_label)
    plt.xlabel('连续驾驶时长（小时）')
    plt.ylabel('昨晚睡眠时长（小时）')
    plt.legend()
    plt.grid(alpha=0.3)
