"""
WebSocket 服务器 - ESP32 摄像头视频流接收
使用 FastAPI + WebSocket
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import json

app = FastAPI(title="AI Glasses WebSocket Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

connected_clients = set()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket端点 - 处理视频流和命令"""
    await websocket.accept()
    connected_clients.add(websocket)
    print(f"[WS] 客户端已连接，当前连接数: {len(connected_clients)}")
    
    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
                if message.get("type") == "command":
                    cmd = message.get("command")
                    print(f"[WS] 收到命令: {cmd}")
                    await websocket.send_text(json.dumps({"status": "ok", "message": f"命令已接收: {cmd}"}))
                elif message.get("type") == "video":
                    print(f"[WS] 收到视频帧")
            except json.JSONDecodeError:
                print(f"[WS] 收到非JSON数据")
                
    except WebSocketDisconnect:
        print(f"[WS] 客户端断开连接")
    finally:
        connected_clients.remove(websocket)
        print(f"[WS] 客户端已断开，当前连接数: {len(connected_clients)}")

@app.get("/")
async def root():
    return {"message": "AI Glasses WebSocket Server"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
