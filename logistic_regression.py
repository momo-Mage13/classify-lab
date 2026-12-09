# -*- coding: utf-8 -*-
# 手写逻辑回归（参照 PPT【例8.4】）
# 函数 1～4 与实验八相同，可以直接使用实验八中写好的代码
import numpy as np


# 函数1：定义 Sigmoid 函数
# 输入：z，一个数或 numpy 数组
# 输出：与 z 形状相同的结果，取值在 0～1 之间
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# 函数2：定义对数损失函数
# 输入：h，sigmoid 的结果，形状 (m,)；y，真实标签，形状 (m,)
# 输出：损失值（一个数）
def loss(h, y):
    return np.mean(-y * np.log(h) - (1 - y) * np.log(1 - h))


# 函数3：用矩阵计算梯度
# 输入：X，第一列全为 1 的特征矩阵，形状 (m, 3)；h，形状 (m,)；y，形状 (m,)
# 输出：梯度，形状 (3,)
def gradient(X, h, y):
    m = len(y)
    return np.dot(X.T, h - y) / m


# 函数4：逻辑回归过程
# 输入：x，特征，形状 (m, 2)；y，标签，形状 (m,)；lr，学习率；num_iter，最多迭代轮数；threshold，收敛阈值
# 输出：loss_list，每一轮的损失；w，训练好的参数 [w0, w1, w2]
def Logistic_Regression(x, y, lr, num_iter, threshold):
    m = len(y)
    # 在 x 前加一列 1，得到形状 (m, 3) 的 X
    X = np.hstack([np.ones((m, 1)), x])
    w = np.zeros(X.shape[1])
    loss_list = []
    prev_loss = None
    for i in range(num_iter):
        # 用当前 w 计算 h 和梯度，更新 w
        h = sigmoid(np.dot(X, w))
        g = gradient(X, h, y)
        w = w - lr * g
        # 用更新后的 w 重新计算损失并记录
        cur_loss = loss(sigmoid(np.dot(X, w)), y)
        loss_list.append(cur_loss)
        # 相邻两轮损失之差小于阈值则收敛停止
        if prev_loss is not None and abs(cur_loss - prev_loss) < threshold:
            break
        prev_loss = cur_loss
    return loss_list, w


# 函数5：用训练好的参数 w 预测类别
# 输入：x，特征，形状 (m, 2)（不含 1 那一列）；w，参数 [w0, w1, w2]
# 输出：预测的类别，numpy 数组，形状 (m,)，疲劳概率 >= 0.5 为 1，否则为 0
def predict(x, w):
    m = len(x)
    X = np.hstack([np.ones((m, 1)), x])
    h = sigmoid(np.dot(X, w))
    return (h >= 0.5).astype(int)
