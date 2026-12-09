# -*- coding: utf-8 -*-
# 实验九 主流程（已写好，不需要修改）
import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split

from logistic_regression import sigmoid, Logistic_Regression, predict
from sklearn_models import train_lda, train_perceptron, get_line
from draw import draw_loss, draw_lines

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Arial Unicode MS']  # 显示中文
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def show_w(name, w):
    print('       %s  g(x) = %8.4f + %7.4f*x1 + %7.4f*x2' % (name, w[0], w[1], w[2]))


# ---------------- 第1步 读取数据 ----------------
df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'drivers.csv'))
x = df[['drive_hours', 'sleep_hours']].values    # 特征：连续驾驶时长、昨晚睡眠时长
y = df['fatigue'].values                          # 标签：1 疲劳，0 不疲劳
print('第1步  读取数据：%d 名司机，其中疲劳 %d 名' % (len(y), y.sum()))

# ---------------- 第2步 划分训练集和测试集 ----------------
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
print('\n第2步  划分数据：训练集 %d 名，测试集 %d 名' % (len(y_train), len(y_test)))

# ---------------- 第3步 三种方法训练 ----------------
print('\n第3步  训练（只用训练集）')
print('   (1) 手写逻辑回归（学习率 0.01，收敛阈值 1e-06，最多 10000 轮）')
loss_list, w_lr = Logistic_Regression(x_train, y_train, 0.01, 10000, 1e-6)
for i in range(0, len(loss_list), 1000):
    print('       第 %5d 轮  损失 = %.6f' % (i + 1, loss_list[i]))
if (len(loss_list) - 1) % 1000 != 0:
    print('       第 %5d 轮  损失 = %.6f' % (len(loss_list), loss_list[-1]))
if len(loss_list) < 10000:
    print('       → 第 %d 轮收敛，停止迭代' % len(loss_list))
else:
    print('       → 迭代满 10000 轮，停止迭代')

print('   (2) 线性判别分析')
model_lda = train_lda(x_train, y_train)
w_lda = get_line(model_lda)

print('   (3) 感知器（random_state=0）')
model_p = train_perceptron(x_train, y_train, 0)
w_p = get_line(model_p)

print('\n       三种方法得到的分类函数（x1 驾驶时长，x2 睡眠时长）：')
show_w('手写逻辑回归', w_lr)
show_w('线性判别分析', w_lda)
show_w('感知器      ', w_p)

# ---------------- 第4步 测试集准确率 ----------------
pred_lr = predict(x_test, w_lr)
pred_lda = model_lda.predict(x_test)
pred_p = model_p.predict(x_test)
acc_lr = np.mean(pred_lr == y_test)
acc_lda = np.mean(pred_lda == y_test)
acc_p = np.mean(pred_p == y_test)
print('\n第4步  测试集准确率')
print('       手写逻辑回归  %.1f%%' % (acc_lr * 100))
print('       线性判别分析  %.1f%%' % (acc_lda * 100))
print('       感知器        %.1f%%' % (acc_p * 100))

# ---------------- 第5步 画图 ----------------
print('\n第5步  画图（保存在 output 文件夹）')
y_min, y_max = x[:, 1].min() - 0.5, x[:, 1].max() + 0.5

# 图1 手写逻辑回归的损失曲线
plt.figure(figsize=(8, 5))
draw_loss(loss_list)
plt.title('图1 手写逻辑回归的损失曲线')
plt.savefig(os.path.join(OUTPUT_DIR, 'fig1_loss.png'), dpi=120)

# 图2 三种方法的分类线
plt.figure(figsize=(8, 6))
draw_lines(x_test, y_test, [w_lr, w_lda, w_p],
           ['手写逻辑回归 %.1f%%' % (acc_lr * 100),
            '线性判别分析 %.1f%%' % (acc_lda * 100),
            '感知器 %.1f%%' % (acc_p * 100)])
plt.ylim(y_min, y_max)
plt.title('图2 三种方法的分类线（测试集）')
plt.savefig(os.path.join(OUTPUT_DIR, 'fig2_three_lines.png'), dpi=120)

# 图3 感知器换不同的 random_state
w_list = []
label_list = []
for rs in [0, 1, 2, 3]:
    model = train_perceptron(x_train, y_train, rs)
    acc = np.mean(model.predict(x_test) == y_test)
    w_list.append(get_line(model))
    label_list.append('random_state=%d  %.1f%%' % (rs, acc * 100))
plt.figure(figsize=(8, 6))
draw_lines(x_test, y_test, w_list, label_list)
plt.ylim(y_min, y_max)
plt.title('图3 感知器换不同的 random_state（测试集）')
plt.savefig(os.path.join(OUTPUT_DIR, 'fig3_perceptron.png'), dpi=120)
print('       图1、图2、图3 已保存')

# ---------------- 第6步 预测 ----------------
print('\n第6步  预测（1 疲劳，0 不疲劳）')
drivers = [['老王', 5.5, 5.0], ['小李', 1.5, 8.0], ['张师傅', 3.0, 5.5]]
for name, drive, sleep in drivers:
    x_new = np.array([[drive, sleep]])
    p = sigmoid(np.dot(np.array([1, drive, sleep]), w_lr))
    print('       %s：连续驾驶 %.1f 小时，昨晚睡 %.1f 小时' % (name, drive, sleep))
    print('             手写逻辑回归 %d（疲劳概率 %.1f%%）  线性判别分析 %d  感知器 %d'
          % (predict(x_new, w_lr)[0], p * 100, model_lda.predict(x_new)[0], model_p.predict(x_new)[0]))

plt.show()
