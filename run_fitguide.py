"""Run the local service and print the phone connection details."""
import argparse
import getpass
import os
import secrets
import socket
import sys
from pathlib import Path

# Embedded Python must resolve this release, rather than another FitGuide copy.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))  # routing lookup; no datagram sent
            return sock.getsockname()[0]
    except OSError:
        return "电脑局域网IP"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lan", action="store_true", help="allow devices on the local network")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--local-miniapp", action="store_true", help="configure this copy of the Mini Program to connect to this computer")
    parser.add_argument("--configure-equipment", action="store_true", help="enter the EasyDL API URL and application credentials for this run")
    parser.add_argument("--configure-quality", action="store_true", help="enter action-quality API configuration for this run")
    parser.add_argument("--configure-video-quality", action="store_true", help="enter four video-quality APIs and credentials for this run")
    args = parser.parse_args()
    if args.local_miniapp:
        import json
        configuration = {"BASE_URL": f"http://{lan_ip() if args.lan else '127.0.0.1'}:{args.port}", "AUTH_MODE": "local"}
        (Path(__file__).resolve().parent/"miniprogram"/"config.js").write_text(
            "module.exports = "+json.dumps(configuration,ensure_ascii=False)+"\n",encoding="utf-8")
        print("当前副本的小程序已切换为本机调试模式，请重新编译；手机连接密钥仍需在设置页填写。",flush=True)
    if args.configure_video_quality:
        from backend.equipment import valid_service_url
        key = getpass.getpass('四个视频服务所属应用的 API Key（输入隐藏）: ').strip()
        secret = getpass.getpass('该应用的 Secret Key（输入隐藏）: ').strip()
        if not key or not secret:
            parser.error('视频应用 API Key 和 Secret Key 必须填写完整')
        os.environ.update(EASYDL_VIDEO_API_KEY=key,EASYDL_VIDEO_SECRET_KEY=secret)
        for task in ('KIE', 'KFE', 'Elbow', 'Knees'):
            prefix = 'EASYDL_'+task.upper()
            default = 'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/video_cls/fitguide'+task.lower()+'v1'
            endpoint = input(task+' 视频 API 地址 ['+default+']: ').strip() or default
            if not valid_service_url(endpoint):
                parser.error('请填写完整的 HTTPS 视频分类接口地址')
            version = input(task+' 模型版本号（找不到可直接回车）: ').strip() or 'unversioned'
            os.environ.update({prefix+'_API_URL':endpoint, prefix+'_MODEL_VERSION':version})
    if args.configure_quality:
        from backend.equipment import valid_service_url
        endpoint = input("动作评价 API 完整 HTTPS 地址: ").strip().rstrip("/")
        if not valid_service_url(endpoint):
            parser.error("请填写已发布图像分类 API 的完整 HTTPS 地址")
        key = getpass.getpass("动作评价 API Key（输入隐藏）: ").strip()
        secret = getpass.getpass("动作评价 Secret Key（输入隐藏）: ").strip()
        version = input("实际发布的模型版本号: ").strip()
        if not key or not secret or not version:
            parser.error("动作模型密钥和版本号必须填写完整")
        os.environ.update(EASYDL_QUALITY_API_URL=endpoint, EASYDL_QUALITY_API_KEY=key,
                          EASYDL_QUALITY_SECRET_KEY=secret, EASYDL_QUALITY_MODEL_VERSION=version)
    if args.configure_equipment:
        from backend.equipment import valid_service_url
        endpoint = input("EasyDL 服务详情中的接口地址: ").strip().rstrip("/")
        if not valid_service_url(endpoint):
            parser.error("接口地址格式不正确，请完整复制 EasyDL 服务详情中的 HTTPS 地址")
        key = getpass.getpass("EasyDL API Key（输入时不显示）: ").strip()
        secret = getpass.getpass("EasyDL Secret Key（输入时不显示）: ").strip()
        if not key or not secret:
            parser.error("未输入完整应用密钥；不配置模型时可直接省略 --configure-equipment")
        os.environ["EASYDL_API_URL"] = endpoint
        os.environ["EASYDL_API_KEY"] = key
        os.environ["EASYDL_SECRET_KEY"] = secret
    if args.lan:
        os.environ.setdefault("FITGUIDE_ACCESS_KEY", secrets.token_urlsafe(9))
        if not os.environ["FITGUIDE_ACCESS_KEY"]:
            parser.error("LAN mode requires a non-empty FITGUIDE_ACCESS_KEY")
        print(f"手机连接地址: http://{lan_ip()}:{args.port}", flush=True)
        print(f"连接密钥: {os.environ['FITGUIDE_ACCESS_KEY']}", flush=True)
    print(f"本机地址: http://127.0.0.1:{args.port}", flush=True)
    if all(os.environ.get(name, "").strip() for name in
           ("EASYDL_QUALITY_API_URL", "EASYDL_QUALITY_API_KEY", "EASYDL_QUALITY_SECRET_KEY")):
        print("动作评价: 已填写 EasyDL 配置，实际可用性在首次调用时验证；版本标识: " +
              os.environ.get("EASYDL_QUALITY_MODEL_VERSION", "unversioned"), flush=True)
    else:
        print("云端专项评价: 未配置；原接口可按需使用 --configure-quality 配置", flush=True)
    print("实时动作纠正 / 上传视频本地逐次评价: 使用本地 MediaPipe + 时序规则，无需 EasyDL 密钥", flush=True)
    from backend.video_quality import VideoQualityModel, ADVICE
    for task in ADVICE:
        state = VideoQualityModel(task).status()
        print(task+' 视频模型: '+('已配置，待真实调用验证' if state['configured'] else '未配置'), flush=True)
    if all(os.environ.get(name, "").strip() for name in
           ("EASYDL_API_URL", "EASYDL_API_KEY", "EASYDL_SECRET_KEY")):
        print("器材识别: 已填写 EasyDL 在线模型配置，实际可用性将在首次识别时验证", flush=True)
    else:
        print("器材识别: 未配置；手选与扫码仍可用。配置模型时加 --configure-equipment", flush=True)
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
