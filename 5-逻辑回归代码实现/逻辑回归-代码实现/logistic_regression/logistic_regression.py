import numpy as np
from scipy.optimize import minimize

from utils.features import prepare_for_training
from utils.hypothesis import sigmoid

class LogisticRegression:
    """逻辑回归分类器
    
    这是一个可以处理多分类问题的逻辑回归分类器。它支持数据预处理（多项式特征、正弦特征）
    以及特征标准化。使用梯度下降法优化模型参数。
    """
    
    def __init__(self,data,labels,polynomial_degree = 0,sinusoid_degree = 0,normalize_data=False):
        """初始化逻辑回归模型
        
        参数:
            data: 训练数据,shape为(样本数,特征数)的numpy数组
            labels: 训练标签,shape为(样本数,1)的numpy数组
            polynomial_degree: 多项式特征的次数,默认为0表示不使用多项式特征
            sinusoid_degree: 正弦特征的次数,默认为0表示不使用正弦特征
            normalize_data: 是否对特征进行标准化,默认为False
        """
        # 对数据进行预处理,得到处理后的数据、特征均值和标准差
        (data_processed,
         features_mean, 
         features_deviation)  = prepare_for_training(data, polynomial_degree, sinusoid_degree,normalize_data=False)
         
        # 保存预处理后的数据和参数
        self.data = data_processed  # 预处理后的训练数据
        self.labels = labels  # 训练标签，有重复的标签
        self.unique_labels = np.unique(labels)  # 所有不重复的类别,返回numpy数组类型
        self.features_mean = features_mean  # 特征均值,用于标准化
        self.features_deviation = features_deviation  # 特征标准差,用于标准化
        self.polynomial_degree = polynomial_degree  # 多项式特征次数
        self.sinusoid_degree = sinusoid_degree  # 正弦特征次数
        self.normalize_data = normalize_data  # 是否标准化数据的标记
        
        # 初始化模型参数theta
        num_features = self.data.shape[1]  # 特征数 (shape[1]表示取矩阵的列数,即特征维度)
        num_unique_labels = np.unique(labels).shape[0]  # 类别数
        self.theta = np.zeros((num_unique_labels,num_features))  # 参数矩阵,每个类别一组参数
        
    def train(self,max_iterations=1000):
        """训练逻辑回归模型
        
        使用梯度下降法训练模型,对每个类别都训练一个二分类器(one-vs-all方法)
        
        参数:
            max_iterations: 最大迭代次数,默认1000次
            
        返回:
            theta: 训练得到的参数
            cost_histories: 每个类别训练过程中的损失函数历史
        """
        cost_histories = []  # 记录每个类别训练过程中的损失函数值
        num_features = self.data.shape[1]
        
        # 遍历每个类别标签,为每个类别训练一个二分类器
        
        for label_index, unique_label in enumerate(self.unique_labels):
        # enumerate会同时返回（数组）索引和元素值:
        # label_index是类别的索引(0,1,2...),用于在self.theta中定位当前类别的参数
        # unique_label是具体的类别值,用于生成当前类别的二分类标签
            
            # 复制当前类别（由于每次只训练对一个标签的二分类任务）的初始参数
            # theta是训练核心
            current_initial_theta = np.copy(self.theta[label_index].reshape(num_features,1))
            

            # 将当前类别的样本标记为1,其他类别标记为0
            # 先得到bool列表，再转化为数值型
            current_lables = (self.labels == unique_label).astype(float)

            # 使用梯度下降训练当前类别的分类器
            (current_theta,cost_history) = LogisticRegression.gradient_descent(self.data,
                                                                             current_lables,
                                                                             current_initial_theta,
                                                                             max_iterations)
            self.theta[label_index] = current_theta.T  # 保存训练得到的参数
            #self.theta:k*n
            #current_theta:n*1

            cost_histories.append(cost_history)  # 保存代价函数历史
            #cost_history:1*max_iterations
            #cost_histories:k*max_iterations
            
        return self.theta,cost_histories
            
    @staticmethod        
    def gradient_descent(data,labels,current_initial_theta,max_iterations):
        """执行梯度下降优化
        
        使用scipy的minimize函数进行优化,采用共轭梯度法(CG)
        
        参数:
            data: 训练数据
            labels: 训练标签
            current_initial_theta: 初始参数
            max_iterations: 最大迭代次数
        """
        cost_history = []  # 记录代价函数历史
        num_features = data.shape[1]
        
        # 将二维的初始参数转换为一维数组，因为scipy.minimize要求x0必须是一维的
        initial_theta_flattened = current_initial_theta.flatten()
        
        # 使用scipy的minimize函数进行优化
        result = minimize(
            # 优化目标:最小化代价函数
            lambda current_theta:LogisticRegression.cost_function(data,labels,current_theta.reshape(num_features,1)),
            
            # 传入一维的初始参数
            initial_theta_flattened,  # 修改这里：使用一维数组
            
            method = 'CG',  # 选择优化策略：使用共轭梯度法

            # 计算梯度，梯度迭代计算公式
            jac = lambda current_theta:LogisticRegression.gradient_step(data,labels,current_theta.reshape(num_features,1)),

            # 记录每次迭代的代价函数值
            callback = lambda current_theta:cost_history.append(LogisticRegression.cost_function(data,labels,current_theta.reshape((num_features,1)))),
            
            # 迭代次数
            options={'maxiter': max_iterations}                                               
            )
        
        # 检查优化是否成功
        if not result.success:
            raise ArithmeticError('Can not minimize cost function'+result.message)
            
        optimized_theta = result.x.reshape(num_features,1)  # 获取优化后的参数

        return optimized_theta,cost_history
        
    @staticmethod 
    def cost_function(data,labels,theta):    
        """计算逻辑回归的代价函数值
        
        代价函数采用交叉熵(Cross Entropy)形式
        """
        num_examples = data.shape[0] #样本量
        predictions = LogisticRegression.hypothesis(data,theta)  # 计算预测值（为一的概率）

        # 分别计算正例(y=1)和负例(y=0)的代价
        y_is_set_cost = np.dot(labels[labels == 1].T,np.log(predictions[labels == 1]))
        y_is_not_set_cost = np.dot(1-labels[labels == 0].T,np.log(1-predictions[labels == 0]))
        # 计算总代价
        cost = (-1/num_examples)*(y_is_set_cost+y_is_not_set_cost)
        return cost
        
    @staticmethod 
    def hypothesis(data,theta):#hypothesis译为假设前提
        """计算逻辑回归的假设函数(预测函数)
        
        使用sigmoid函数将线性预测值转换为0-1之间的概率
        """
        predictions = sigmoid(np.dot(data,theta))
        return  predictions
    
    @staticmethod     
    def gradient_step(data,labels,theta):
        """计算梯度
        
        计算代价函数关于参数theta的梯度
        """
        num_examples = labels.shape[0]#样本数量

        predictions = LogisticRegression.hypothesis(data,theta)  # 计算预测值

        label_diff = predictions - labels  # 预测值与真实值的差异
        # 计算梯度
        # 计算梯度: ∇J(θ) = (1/m) * X^T * (h_θ(X) - y)
        # 其中:
        # m = num_examples: 样本数量
        # X^T = data.T: 特征矩阵的转置
        # h_θ(X) - y = label_diff: 预测值与真实值的差
        gradients = (1/num_examples)*np.dot(data.T,label_diff)
        #data:m*n
        #label_diff:m*1
        #gradients:n*1

        return gradients.T.flatten()#转置并拉长为一维向量
    
    def predict(self,data):
        """使用训练好的模型进行预测
        
        对新数据进行预处理,然后用训练好的参数进行预测
        
        参数:
            data: 要预测的数据
            
        返回:
            预测的类别标签
        """
        num_examples = data.shape[0]
        # 对预测数据进行预处理
        data_processed = prepare_for_training(data, 
                                           self.polynomial_degree,
                                           self.sinusoid_degree,
                                           self.normalize_data)[0]#只获取处理后的数据
        # 计算每个类别的预测概率
        prob = LogisticRegression.hypothesis(data_processed,self.theta.T)
        # prob:样本数量*类别数量,m*k
        
        # 选择概率最大的类别作为预测结果
        max_prob_index = np.argmax(prob, axis=1) #沿行取出最大值
        # max_prob_index:样本数量*1,m*1
        
        # 创建一个空数组用于存储预测的类别标签
        # shape与max_prob_index相同,dtype=object允许存储任意类型的标签
        class_prediction = np.empty(max_prob_index.shape, dtype=object)
        
        # 遍历所有唯一的类别标签
        for index, label in enumerate(self.unique_labels):
            # 将预测概率最大的索引对应的位置填充为相应的类别标签
            # max_prob_index == index 创建一个布尔掩码,标识预测为当前类别的样本
            # class_prediction[布尔掩码] = label 将对应位置赋值为当前类别标签
            class_prediction[max_prob_index == index] = label
            
        # 将预测结果重塑为(样本数量,1)的二维数组并返回
        # reshape确保输出维度与输入数据格式一致
        return class_prediction.reshape((num_examples, 1))
