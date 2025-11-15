import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from logistic_regression import LogisticRegression


data = pd.read_csv('C:\\Users\\31456\\Desktop\\own-world\\论文代码学习\\机器学习实训营（原理+复现+实验）\\5-逻辑回归代码实现\\逻辑回归-代码实现\\data\\iris.csv')
iris_types = ['SETOSA','VERSICOLOR','VIRGINICA']

x_axis = 'petal_length'
y_axis = 'petal_width'
#两个特征

for iris_type in iris_types:
    plt.scatter(data[x_axis][data['class']==iris_type],
                data[y_axis][data['class']==iris_type],
                #该类别的点的特征x_axis，y_axis


                label = iris_type
                )
plt.legend()
plt.show()

num_examples = data.shape[0]
x_train = data[[x_axis,y_axis]].values.reshape((num_examples,2))
#value将dataframe转换为numpy数组
# m*2
y_train = data['class'].values.reshape((num_examples,1))
#value将dataframe转换为numpy数组
# m*1
max_iterations = 1000
polynomial_degree = 0
sinusoid_degree = 0


#实例化
logistic_regression = LogisticRegression(x_train,y_train,polynomial_degree,sinusoid_degree)

#核心模块：train
#self不用传，因为实例化时已经传好了

thetas,cost_histories = logistic_regression.train(max_iterations)



labels=logistic_regression.unique_labels
plt.plot(range(len(cost_histories[0])),cost_histories[0],label=labels[0])#类型一的损失
plt.plot(range(len(cost_histories[1])),cost_histories[1],label=labels[1])#类型二的损失
plt.plot(range(len(cost_histories[2])),cost_histories[2],label=labels[2])#类型三的损失
plt.xlabel('Iterations')
plt.ylabel('Cost')
plt.title('Cost Function History')
plt.legend()
plt.show()

y_train_prections = logistic_regression.predict(x_train)
precision = np.sum(y_train_prections == y_train)/y_train.shape[0] * 100
print ('precision:',precision)
# 获取训练数据的边界值,用于后续生成网格点
x_min = np.min(x_train[:,0])  # 第一个特征的最小值
x_max = np.max(x_train[:,0])  # 第一个特征的最大值
y_min = np.min(x_train[:,1])  # 第二个特征的最小值
y_max = np.max(x_train[:,1])  # 第二个特征的最大值
samples = 150  # 设置网格点的数量

# 在x轴和y轴方向上生成均匀分布的网格点
X = np.linspace(x_min,x_max,samples)  # 在x轴方向上生成150个等间距的点
Y = np.linspace(y_min,y_max,samples)  # 在y轴方向上生成150个等间距的点

# 初始化三个鸢尾花类别的预测结果矩阵
#zeros里可以是一个整数，表示生成一个一维数组
#zeros里可以是一个元组，表示生成一个多维数组

Z_SETOSA = np.zeros((samples,samples))      # 山鸢尾的预测结果矩阵
Z_VERSICOLOR = np.zeros((samples,samples))  # 变色鸢尾的预测结果矩阵
Z_VIRGINICA = np.zeros((samples,samples))   # 维吉尼亚鸢尾的预测结果矩阵

# 对网格中的每个点进行预测,并将结果存储到对应的矩阵中
for x_index,x in enumerate(X):
    for y_index,y in enumerate(Y):#获得对应sample中的位置和值
        data = np.array([[x,y]])  # 将网格点转换为模型输入格式
        prediction = logistic_regression.predict(data)[0][0] # 获取预测结果
        # 注意这里是先运行predict，再运行[0][0]


        # 根据预测的类别,在对应位置标记为1
        if prediction == 'SETOSA':
            Z_SETOSA[x_index][y_index] = 1
        elif prediction == 'VERSICOLOR':
            Z_VERSICOLOR[x_index][y_index] = 1
        elif prediction == 'VIRGINICA':
            Z_VIRGINICA[x_index][y_index] = 1
            
# 绘制散点图,显示训练数据的分布
for iris_type in iris_types:
    plt.scatter(
        x_train[(y_train == iris_type).flatten(),0],  # 选择对应类别的第一个特征
        x_train[(y_train == iris_type).flatten(),1],  # 选择对应类别的第二个特征
        label = iris_type  # 设置图例标签
    )

# 绘制等高线,显示决策边界
plt.contour(X,Y,Z_SETOSA)      # 绘制山鸢尾的决策边界
plt.contour(X,Y,Z_VERSICOLOR)  # 绘制变色鸢尾的决策边界
plt.contour(X,Y,Z_VIRGINICA)   # 绘制维吉尼亚鸢尾的决策边界
plt.show()  # 显示图像
