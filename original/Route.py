import heapq
# import numpy as np


def dijkstra(adj, start, end):
    # 初始化距离表，所有节点距离为无穷大
    distances = {i: float('inf') for i in range(len(adj))}
    distances[start] = 0  # 起点到自身的距离为 0

    # 优先队列，存储 (距离, 节点)
    priority_queue = [(0, start)]

    while priority_queue:
        # 取出当前距离最小的节点
        current_distance, current_node = heapq.heappop(priority_queue)

        # 如果当前节点是目标节点，提前返回结果
        if current_node == end:
            return current_distance

        # 如果当前距离大于已知距离，跳过
        if current_distance > distances[current_node]:
            continue

        # 遍历当前节点的邻居
        for neighbor in range(len(adj[current_node])):
            weight = adj[current_node][neighbor]
            if weight == 1e8:
                continue
            distance = current_distance + weight

            # 如果找到更短的路径，更新距离表
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                heapq.heappush(priority_queue, (distance, neighbor))

    # 如果未找到目标节点，返回无穷大
    return float('inf')



