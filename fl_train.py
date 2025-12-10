import argparse
import random
import subprocess

import ray

from server import Server
from utils.client_socket import ClientSocket
from utils.server_socket import ServerSocket

# 1. 初始化 Ray
ray.init()


@ray.remote
def run_server(script_path, args):
    args_dict = vars(args)
    # 构建参数
    cmd_args = []
    for k, v in args_dict.items():
        if v is not None:
            cmd_args.extend([f"--{k}", str(v)])



    cmd = ["python", script_path, ] + cmd_args

    # 执行并捕获输出
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    print(result)
    print("output:" + result.stdout[:200] if result.stdout else "")
    print("error:" + result.stderr[:200] if result.stderr else "")
    return {
        "id": args.sid,
        "success": result.returncode == 0,
        "output": result.stdout if result.stdout else "",
        "error": result.stderr if result.stderr else ""
    }


def activate_server(args):
    # 要不直接放弃运行文件，改用创建类
    args.socket = ServerSocket(args.num_clients, args.server_port, args.server_ip)

    future = run_server.remote('server.py', args)
    results = ray.get([future])

    print(future)
    print(results)

    # 输出结果
    print(f"\nserver完成:  " + ("成功" if results[0]["success"] == 1 else "失败"))
    print(results[0]['output'])

    ray.shutdown()

# 2. Ray 远程函数
@ray.remote
def run_client(script_path, args):
    base_args = vars(args)  # Namespace 转 dict
    cmd_args = []
    for key, value in base_args.items():
        if value is not None:
            if isinstance(value, bool):
                if value:
                    cmd_args.append(f"--{key}")
            else:
                cmd_args.extend([f"--{key}", str(value)])

    cmd = ["python", script_path] + cmd_args

    # 执行并捕获输出
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return {
        "id": args.cid,
        "success": result.returncode == 0,
        "output": result.stdout[:200] if result.stdout else "",
        "error": result.stderr[:200] if result.stderr else ""
    }




def activate_clients(args):
    rand_nums = set()  # 使用集合来存储已分配的端口号，确保不重复
    futures=[]

    for i in range(1, args.num_clients + 1):
        client_port = random.randint(20000, 60000)  # 随机生成端口号
        while client_port in rand_nums:  # 确保端口号不重复
            client_port = random.randint(20000, 60000)
        rand_nums.add(client_port)

        args.self_port=client_port
        args.cid=i
        args.socket = ClientSocket(i, int(args.server_port), int(args.self_port), server_ip=args.server_ip)

        future = run_client.remote('client.py', args)
        futures.append(future)

    results = ray.get(futures)

    # 输出结果
    success_count = sum(1 for r in results if r["success"])
    print(f"\n完成: {success_count}/{args.num_clients} 成功")

    ray.shutdown()




# 3. 主函数
if __name__ == '__main__':
    # 解析参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_clients', default=8, type=int)
    parser.add_argument('--model', default="TGCRN", type=str)
    parser.add_argument('--dataset', default='PeMSD7', type=str)
    parser.add_argument('--server_port', default='50018', type=str)
    parser.add_argument('--server_ip',default='127.0.0.1',type=str)
    parser.add_argument('--sid', default='0', type=int)
    args = parser.parse_args()

    print(f"启动服务器...")
    activate_server(args)
    print(f"启动 {args.num_clients} 个客户端...")

    activate_clients(args)
