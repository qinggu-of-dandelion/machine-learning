import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from linear_regression import LinearRegression
#注意这种只能导入py文件

data = pd.read_csv('C:\\Users\\31456\\Desktop\\own-world\\论文代码学习\\机器学习实训营（原理+复现+实验）\\2-线性回归代码实现\\线性回归-代码实现\\data\\world-happiness-report-2017.csv')
# 得到训练和测试数据
train_data = data.sample(frac = 0.8)  # 随机抽取80%的数据作为训练集
# sample函数用于从DataFrame中随机抽样
# frac参数指定抽样比例,范围0-1,如frac=0.8表示抽取80%的数据
# random_state参数可以设置随机种子,保证每次抽样结果一致
# replace参数控制是否放回抽样,默认False表示不放回抽样

test_data = data.drop(train_data.index)  # 剩余20%的数据作为测试集

input_param_name = 'Economy..GDP.per.Capita.'  # 设置输入特征为人均GDP
output_param_name = 'Happiness.Score'  # 设置输出标签为幸福指数

x_train = train_data[[input_param_name]].values  # 获取训练集的输入特征数据
y_train = train_data[[output_param_name]].values  # 获取训练集的输出标签数据

x_test = test_data[input_param_name].values  # 获取测试集的输入特征数据
y_test = test_data[output_param_name].values  # 获取测试集的输出标签数据

plt.scatter(x_train,y_train,label='Train data')  # 绘制训练数据散点图
plt.scatter(x_test,y_test,label='Test data')  # 绘制测试数据散点图
plt.xlabel(input_param_name)  # 设置x轴标签
plt.ylabel(output_param_name)  # 设置y轴标签
plt.title('Happy')  # 设置图表标题
plt.legend()  # 显示图例
plt.show()  # 显示图表


num_iterations = 500  # 设置训练迭代次数
learning_rate = 0.01  # 设置学习率

linear_regression = LinearRegression(x_train,y_train)  # 创建线性回归模型实例
#x_train,y_train相当于__init__中的data,labels.
#其余参数有默认值，可不传入

(theta,cost_history) = linear_regression.train(learning_rate,num_iterations)  # 训练模型并获取参数和损失历史

print ('开始时的损失：',cost_history[0])  # 打印初始损失值（列表首位值）
print ('训练后的损失：',cost_history[-1])  # 打印最终损失值（列表末位值）


plt.plot(range(num_iterations),cost_history)  # 绘制损失历史曲线（迭代次数，对应损失）
plt.xlabel('Iter')  # 设置x轴标签为迭代次数
plt.ylabel('cost')  # 设置y轴标签为损失值
plt.title('GD')  # 设置图表标题为梯度下降
plt.show()  # 显示图表


predictions_num = 100  # 设置预测点的数量
x_predictions = np.linspace(x_train.min(),x_train.max(),predictions_num).reshape(predictions_num,1)  
# 生成待预测的x值序列
y_predictions = linear_regression.predict(x_predictions)  # 对生成的x值进行预测



plt.scatter(x_train,y_train,label='Train data')  # 绘制训练数据散点图
plt.scatter(x_test,y_test,label='test data')  # 绘制测试数据散点图
plt.plot(x_predictions,y_predictions,'r',label = 'Prediction')  # 绘制预测结果曲线
plt.xlabel(input_param_name)  # 设置x轴标签
plt.ylabel(output_param_name)  # 设置y轴标签
plt.title('Happy')  # 设置图表标题
plt.legend()  # 显示图例
plt.show()  # 显示图表










