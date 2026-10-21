# from Microservice import *


class Node:

    def __init__(self, n_id):

        self.n_id = n_id  # 注：部署节点唯一id（对内）
        self.n_name = 'Node{}'.format(n_id)  # 注：部署节点唯一名称（对外）
        self.instance_deployed = []  # 注：部署在该节点的实例集合
        self.instance_deployed_number = 0  # 注：部署实例数

    def deploy_instance(self, instances):

        # 注：部署实例
        for instance in instances:
            self.instance_deployed.append(instance)
            self.instance_deployed_number += 1
            instance.node = self

    def undeploy_instance(self, instances):

        # 注：卸载实例
        for instance in instances:
            self.instance_deployed.remove(instance)
            self.instance_deployed_number -= 1
            instance.node = None

    def print_information(self):

        # 打印部署节点详细信息
        print('Node', self.n_name)
        print('Its deployed Instance numbers:', self.instance_deployed_number)
        for instance in self.instance_deployed:
            instance.print_information()





