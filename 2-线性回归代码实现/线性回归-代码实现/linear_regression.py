import numpy as np
from utils.features import prepare_for_training#导入其他位置已经写好的数据预处理代码来使用
class LinearRegression:
    '''
    __init__ 函数名总结
    特殊性：__init__ 是 Python 语言中一个特殊（魔术/dunder）方法名，有其固定的含义和用途，不能随意更改。
    作用（构造函数）：
    它是类的构造函数（Constructor）。
    当创建一个类的实例（对象）时，Python 会自动调用 __init__ 方法。
    主要用于初始化新创建的对象的状态（即设置对象的属性）。
    self 参数：
    __init__ 方法的第一个参数必须是 self（虽然名字可以换，但不建议）。
    self 代表正在被创建和初始化的那个类实例（对象）本身。
    如何使用：
    在你希望对象在创建时就进行特定设置时，定义一个名为 __init__ 的方法。
    在这个方法中，使用 self.attribute_name = value 的方式，将传入的参数值或计算出的值，保存到对象的属性中。
    重要性：
    如果没有 __init__，Python 会提供一个默认的（什么都不做的）初始化。
    通过定义 __init__，你可以控制对象的初始状态，使其拥有必要的数据和配置，为后续的方法调用（如 train, predict）做好准备。
    '''
    def __init__(self,data,labels,polynomial_degree = 0,sinusoid_degree = 0,normalize_data=True):
        #注意，这里的赋值只是在没有对应参数传入时才给对应值，如有传入，按传入值
        """
        1.对数据进行预处理操作
        2.先得到所有的特征个数
        3.初始化参数矩阵
        """
        (data_processed,
         features_mean, 
         features_deviation)  = prepare_for_training(data, polynomial_degree, sinusoid_degree,normalize_data=True)

        # 存储预处理后的数据和相关参数
        self.data = data_processed  # 预处理后的特征数据
        self.labels = labels  # 标签数据
        self.features_mean = features_mean  # 特征均值,用于归一化
        self.features_deviation = features_deviation  # 特征标准差,用于归一化
        self.polynomial_degree = polynomial_degree  # 多项式特征次数
        self.sinusoid_degree = sinusoid_degree  # 三角函数特征次数
        self.normalize_data = normalize_data  # 是否进行归一化的标志
        
        # 初始化模型参数theta为零向量,应该与特征数量相同
        num_features = self.data.shape[1]  # 获取特征数量，1表示给出列的个数
        self.theta = np.zeros((num_features,1))  # 初始化参数矩阵为0，行数为特征数量，列数为1
        
    def train(self,alpha,num_iterations = 500):
        """
        训练模型的入口函数
        参数:
            alpha: 学习率。一般不要太大
            num_iterations: 迭代次数,默认500次
        返回:
            theta: 训练后的参数
            cost_history: 训练过程中的损失历史
        """
        cost_history = self.gradient_descent(alpha,num_iterations)
        return self.theta,cost_history
        
    def gradient_descent(self,alpha,num_iterations):
        """
        梯度下降优化算法的实现，需要在上一个函数中使用
        注意，这里只是在对一个theta进行优化，而不是对所有的theta进行优化
        参数:
            alpha: 学习率
            num_iterations: 迭代次数
        返回:
            cost_history: 记录每次迭代的损失值
        """
        cost_history = []  # 存储每次迭代的损失值
        for _ in range(num_iterations):# 迭代num_iterations次
            self.gradient_step(alpha)  # 执行一步梯度下降
            cost_history.append(self.cost_function(self.data,self.labels))  # 计算并记录当前损失
        return cost_history
        
    def gradient_step(self,alpha):  #真正的梯度下降！！！
        """
        执行一步梯度下降，更新参数theta
        参数:
            alpha: 学习率
        实现:
            1. 计算预测值
            2. 计算误差
            3. 更新参数theta
        """
        num_examples = self.data.shape[0]  # 样本数量，提取行数
        prediction = LinearRegression.hypothesis(self.data,self.theta)  # 计算预测值
        delta = prediction - self.labels  # 计算预测误差,labels是真实值
        theta = self.theta  # 当前参数值
        # 应用梯度下降公式更新参数（批量梯度下降）
        theta = theta - alpha*(1/num_examples)*(np.dot(delta.T,self.data)).T
        self.theta = theta  # 更新参数
        
    def cost_function(self,data,labels):
        """
        计算损失函数值(均方误差)
        参数:
            data: 特征数据
            labels: 标签数据
        返回:
            cost: 损失函数值
        """
        num_examples = data.shape[0]  # 样本数量
        delta = LinearRegression.hypothesis(self.data,self.theta) - labels  # 预测误差
        cost = (1/2)*np.dot(delta.T,delta)/num_examples  # 计算平均损失
        # cost是一个1x1的矩阵，[0][0]用于提取其中的标量值
        # np.dot(delta.T,delta)返回的是矩阵，我们需要其中的实际数值
        # 直接用cost话得到的是矩阵类型，需要用[0][0]提取其中的标量值
        return cost[0][0]
        
    # @staticmethod装饰器表示这是一个静态方法
    # 静态方法不需要实例化就可以调用,不需要传入self参数
    # 用于一些与实例状态无关的通用计算
    @staticmethod
    def hypothesis(data,theta):   
        """
        计算预测值
        参数:
            data: 特征数据
            theta: 模型参数
        返回:
            predictions: 预测结果
        """
        predictions = np.dot(data,theta)  # 线性预测
        return predictions
        
    def get_cost(self,data,labels):  
        """
        计算给定数据的损失值
        参数:
            data: 输入特征数据
            labels: 标签数据
        返回:
            cost: 损失函数值
        """
        # 对输入数据进行预处理
        data_processed = prepare_for_training(data,
         self.polynomial_degree,
         self.sinusoid_degree,
         self.normalize_data
         )[0]# 只需要处理完之后的特征数据，不需要均值和标准差
        
        return self.cost_function(data_processed,labels)
        
    def predict(self,data):
        """
        使用训练好的模型进行预测
        参数:
            data: 需要预测的特征数据
        返回:
            predictions: 预测结果
        """
        # 对预测数据进行预处理
        data_processed = prepare_for_training(data,
         self.polynomial_degree,
         self.sinusoid_degree,
         self.normalize_data
         )[0]
         
        predictions = LinearRegression.hypothesis(data_processed,self.theta)
        
        return predictions
