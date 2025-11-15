import numpy as np

class KMeans:
    """
    KMeans聚类算法的实现类
    
    KMeans算法的主要步骤:
    1. 随机初始化K个聚类中心
    2. 重复以下步骤直到收敛:
       - 为每个数据点分配最近的聚类中心
       - 重新计算每个聚类的中心点
    """
    
    def __init__(self, data, num_clustres):
        """
        初始化KMeans类
        
        参数:
            data: numpy数组，形状为(样本数量, 特征数量)的输入数据
            num_clustres: 整数，期望的聚类数量K
        """
        self.data = data
        self.num_clustres = num_clustres
        
    def train(self, max_iterations):
        """
        训练KMeans模型
        
        参数:
            max_iterations: 最大迭代次数，防止算法无法收敛时的无限循环
            
        返回:
            centroids: 最终的聚类中心点
            closest_centroids_ids: 每个样本所属的聚类编号
        """
        #1.先随机选择K个中心点
        centroids = KMeans.centroids_init(self.data, self.num_clustres)#初始化聚类中心点
        #k*4的矩阵，k个中心点，每个中心点有4个特征

        #2.开始训练
        num_examples = self.data.shape[0]#n个样本，n=150

        # 创建一个空数组（不是0数组）用于存储每个样本点所属的聚类中心编号
        # shape为(样本数量,1),即每个样本对应一个聚类中心的编号
        closest_centroids_ids = np.empty((num_examples, 1))
        
        # 迭代训练过程
        for _ in range(max_iterations):
            
            #3得到当前每一个样本点到K个中心点的距离，找到最近的
            #closest_centroids_ids是一个n*1的矩阵，n是样本个数，每个元素是一个聚类中心的索引
            closest_centroids_ids = KMeans.centroids_find_closest(self.data, centroids)

            #4.进行中心点位置更新
            # 调用centroids_compute方法重新计算聚类中心点
            # 参数说明:
            # self.data: 输入的数据集，形状为(样本数量, 特征数量)
            # closest_centroids_ids: 每个样本所属的聚类编号，形状为(样本数量, 1)  
            # self.num_clustres: 聚类数量K
            centroids = KMeans.centroids_compute(self.data, closest_centroids_ids, self.num_clustres)
        return centroids, closest_centroids_ids
                
    @staticmethod    
    def centroids_init(data, num_clustres):
        """
        初始化聚类中心点
        
        通过随机选择数据集中的K个样本点作为初始聚类中心
        
        参数:
            data: 输入数据集
            num_clustres: 聚类数量K
            
        返回:
            centroids: 初始化的聚类中心点
        """
        num_examples = data.shape[0]#样本个数

        # 生成随机排列的索引
        # 使用numpy的随机排列函数生成一个0到num_examples-1的随机排列数组
        # 这样可以随机选择样本点作为初始聚类中心，避免选择固定的样本点
        random_ids = np.random.permutation(num_examples)

        # 选择前K个样本点作为初始中心点
        centroids = data[random_ids[:num_clustres], :]
        #k*4的矩阵，k个中心点，每个中心点有4个特征

        return centroids
    
    @staticmethod 
    def centroids_find_closest(data, centroids):
        """
        为每个样本找到最近的聚类中心
        
        使用欧氏距离计算每个样本到所有聚类中心的距离，选择最近的中心
        
        参数:
            data: 输入数据集
            centroids: 当前的聚类中心点
            
        返回:
            closest_centroids_ids: 每个样本对应的最近聚类中心的编号
        """
        num_examples = data.shape[0]#样本个数
        num_centroids = centroids.shape[0]#中心点个数
        closest_centroids_ids = np.zeros((num_examples, 1))#每个样本最近样本点记录
        
        # 遍历每个样本点
        for example_index in range(num_examples):
            distance = np.zeros((num_centroids, 1))
            #其实也可以使用empty
            #用于储存每个样本到每个中心点的距离

            # 计算该样本到每个聚类中心的距离
            for centroid_index in range(num_centroids):
                distance_diff = data[example_index, :] - centroids[centroid_index, :]
                #行是样本索引或中心点索引（每次只选一个），列是特征索引（全选）

                # 计算欧氏距离的平方
                distance[centroid_index] = np.sum(distance_diff**2)
            # 选择距离最小的聚类中心
            
            # np.argmin(distance)返回distance数组中最小值的"索引"
            # 将当前样本点分配给距离最近的聚类中心
            closest_centroids_ids[example_index] = np.argmin(distance)
        return closest_centroids_ids
    
    @staticmethod
    def centroids_compute(data, closest_centroids_ids, num_clustres):
        """
        重新计算聚类中心点
        
        通过计算属于每个聚类的所有样本点的均值来更新聚类中心
        
        参数:
            data: 输入数据集
            closest_centroids_ids: 每个样本所属的聚类编号
            num_clustres: 聚类数量K
            
        返回:
            centroids: 更新后的聚类中心点
        """
        num_features = data.shape[1]#特征个数：4
        centroids = np.zeros((num_clustres, num_features))#k*4的矩阵，重置为0

        # 遍历每个聚类中心
        for centroid_id in range(num_clustres):

            # 找到属于当前聚类的所有样本点
            closest_ids = closest_centroids_ids == centroid_id
            #closest_ids是一个n*1的矩阵，n是样本个数，每个元素是一个聚类中心的索引
            
            # 计算这些样本点的均值作为新的中心点
            # closest_ids.flatten()将布尔索引数组展平成一维
            # data[closest_ids.flatten(), :]选择属于当前聚类的所有样本点
            # np.mean(..., axis=0)沿着列计算均值,得到特征的平均值
            # 最终得到新的聚类中心点坐标
            centroids[centroid_id] = np.mean(data[closest_ids.flatten(), :], axis=0)
        return centroids
