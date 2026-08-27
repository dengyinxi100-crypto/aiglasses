from flask import Flask, render_template_string, request, jsonify
from .route_planner import RoutePlanner
import threading
import time

class WebNavigationService:
    def __init__(self, api_key: str, host: str = "0.0.0.0", port: int = 5000):
        self.app = Flask(__name__)
        self.host = host
        self.port = port
        self.route_planner = RoutePlanner(api_key)
        self.running = False
        self.thread = None
        
        self._setup_routes()
    
    def _setup_routes(self):
        @self.app.route('/')
        def index():
            return render_template_string('''<!doctype html>
<html>
<head>
    <meta charset="utf-8">
    <title>AI眼镜导航系统</title>
    <style>
        body { padding: 20px; font-family: Arial; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { color: #2196F3; text-align: center; margin-bottom: 30px; }
        .nav-tabs { display: flex; gap: 10px; margin-bottom: 20px; }
        .nav-tab { padding: 10px 20px; cursor: pointer; border: none; border-radius: 4px; background: #e0e0e0; }
        .nav-tab.active { background: #2196F3; color: white; }
        .tab-content { display: none; padding: 20px; background: white; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .tab-content.active { display: block; }
        .form-group { margin-bottom: 15px; }
        label { display: inline-block; width: 100px; margin-right: 10px; }
        input { padding: 8px; width: 300px; border: 1px solid #ccc; border-radius: 4px; }
        .btn { padding: 10px 24px; background: #2196F3; color: white; border: none; border-radius: 4px; cursor: pointer; }
        .btn:hover { background: #1976D2; }
        .btn-success { background: #4CAF50; }
        .btn-success:hover { background: #388E3C; }
        #map-container { width: 100%; height: 500px; border: 2px solid #ccc; border-radius: 8px; margin-top: 20px; }
        #route-info { margin-top: 20px; padding: 20px; background: #f9f9f9; border-radius: 8px; }
        .route-summary { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 20px; }
        .summary-card { padding: 15px; background: white; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .summary-label { font-size: 12px; color: #666; }
        .summary-value { font-size: 24px; font-weight: bold; color: #2196F3; }
        .steps-list { max-height: 300px; overflow-y: auto; }
        .step-item { padding: 10px; border-bottom: 1px solid #eee; display: flex; align-items: center; }
        .step-item:last-child { border-bottom: none; }
        .step-number { width: 30px; height: 30px; background: #2196F3; color: white; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold; }
        .step-info { flex: 1; }
        .step-instruction { font-weight: bold; }
        .step-distance { font-size: 12px; color: #666; }
        .status-bar { padding: 10px; margin-bottom: 20px; border-radius: 4px; }
        .status-success { background: #e8f5e9; color: #2e7d32; }
        .status-error { background: #ffebee; color: #c62828; }
        .status-info { background: #e3f2fd; color: #1565c0; }
        .search-results { margin-top: 20px; }
        .place-item { padding: 15px; border: 1px solid #eee; border-radius: 8px; margin-bottom: 10px; cursor: pointer; }
        .place-item:hover { background: #f5f5f5; }
        .place-name { font-weight: bold; }
        .place-address { font-size: 12px; color: #666; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 AI眼镜导航系统</h1>
        
        <div id="status" class="status-bar status-info">
            <strong>状态：</strong><span id="status-text">系统就绪</span>
        </div>
        
        <div class="nav-tabs">
            <div class="nav-tab active" onclick="showTab('nav-tab')">路线规划</div>
            <div class="nav-tab" onclick="showTab('search-tab')">地点搜索</div>
            <div class="nav-tab" onclick="showTab('status-tab')">导航状态</div>
        </div>
        
        <div id="nav-tab" class="tab-content active">
            <div class="form-group">
                <label>起点:</label>
                <input type="text" id="start-input" placeholder="输入起点地址" value="北京市地震局">
            </div>
            <div class="form-group">
                <label>终点:</label>
                <input type="text" id="end-input" placeholder="输入终点地址" value="亦庄文化园地铁站">
            </div>
            <button class="btn" onclick="planRoute()">🔄 规划路线</button>
            <button class="btn btn-success" onclick="startNavigation()">▶️ 开始导航</button>
            
            <div id="route-info" style="display: none;">
                <h3>📍 路线概览</h3>
                <div class="route-summary" id="route-summary"></div>
                <h4>🚶 导航步骤</h4>
                <div class="steps-list" id="steps-list"></div>
            </div>
        </div>
        
        <div id="search-tab" class="tab-content">
            <div class="form-group">
                <label>搜索:</label>
                <input type="text" id="search-input" placeholder="搜索地点...">
                <label>城市:</label>
                <input type="text" id="city-input" placeholder="城市" value="北京">
            </div>
            <button class="btn" onclick="searchPlaces()">🔍 搜索</button>
            <div class="search-results" id="search-results"></div>
        </div>
        
        <div id="status-tab" class="tab-content">
            <h3>📊 导航状态</h3>
            <div id="nav-status">
                <p>当前位置: <span id="current-location">未知</span></p>
                <p>当前步骤: <span id="current-step">0</span> / <span id="total-steps">0</span></p>
                <p>剩余距离: <span id="remaining-distance">0</span> 米</p>
                <p>预计到达: <span id="eta">计算中...</span></p>
            </div>
        </div>
    </div>

    <script>
        function updateStatus(msg, type) {
            document.getElementById('status').className = 'status-bar ' + type;
            document.getElementById('status-text').textContent = msg;
        }
        
        function showTab(tabId) {
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            document.querySelector(`.nav-tab[onclick="showTab('${tabId}')"]`).classList.add('active');
            document.getElementById(tabId).classList.add('active');
        }
        
        async function planRoute() {
            const start = document.getElementById('start-input').value.trim();
            const end = document.getElementById('end-input').value.trim();
            
            if (!start || !end) {
                updateStatus('请输入起点和终点', 'status-error');
                return;
            }
            
            updateStatus('正在规划路线...', 'status-info');
            
            try {
                const response = await fetch('/api/plan_route', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ start, end })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    updateStatus('路线规划成功！', 'status-success');
                    displayRoute(data.data);
                } else {
                    updateStatus('路线规划失败: ' + data.message, 'status-error');
                }
            } catch (error) {
                updateStatus('请求失败: ' + error.message, 'status-error');
            }
        }
        
        function displayRoute(data) {
            document.getElementById('route-info').style.display = 'block';
            
            const summary = `
                <div class="summary-card">
                    <div class="summary-label">起点</div>
                    <div class="summary-value" style="font-size:14px;">${data.start_address}</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">终点</div>
                    <div class="summary-value" style="font-size:14px;">${data.end_address}</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">总距离</div>
                    <div class="summary-value">${data.total_distance_km} km</div>
                </div>
                <div class="summary-card">
                    <div class="summary-label">预计时间</div>
                    <div class="summary-value">${data.total_time_minutes} 分钟</div>
                </div>
            `;
            document.getElementById('route-summary').innerHTML = summary;
            
            let stepsHtml = '';
            data.steps.forEach((step, index) => {
                stepsHtml += `
                    <div class="step-item">
                        <div class="step-number">${index + 1}</div>
                        <div class="step-info">
                            <div class="step-instruction">${step.instruction}</div>
                            <div class="step-distance">距离: ${step.distance} 米</div>
                        </div>
                    </div>
                `;
            });
            document.getElementById('steps-list').innerHTML = stepsHtml;
        }
        
        async function startNavigation() {
            updateStatus('开始导航...', 'status-info');
            
            try {
                const response = await fetch('/api/start_navigation', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                
                const data = await response.json();
                if (data.success) {
                    updateStatus('导航已启动', 'status-success');
                    updateNavStatus(data.data);
                } else {
                    updateStatus('导航启动失败', 'status-error');
                }
            } catch (error) {
                updateStatus('请求失败', 'status-error');
            }
        }
        
        function updateNavStatus(data) {
            document.getElementById('current-step').textContent = data.current_step;
            document.getElementById('total-steps').textContent = data.total_steps;
            document.getElementById('remaining-distance').textContent = data.remaining_distance;
        }
        
        async function searchPlaces() {
            const keywords = document.getElementById('search-input').value.trim();
            const city = document.getElementById('city-input').value.trim();
            
            if (!keywords) {
                updateStatus('请输入搜索关键词', 'status-error');
                return;
            }
            
            updateStatus('搜索中...', 'status-info');
            
            try {
                const response = await fetch('/api/search_places', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ keywords, city })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    updateStatus(`找到 ${data.data.length} 个结果`, 'status-success');
                    displaySearchResults(data.data);
                } else {
                    updateStatus('搜索失败', 'status-error');
                }
            } catch (error) {
                updateStatus('请求失败', 'status-error');
            }
        }
        
        function displaySearchResults(places) {
            let html = '';
            places.forEach(place => {
                html += `
                    <div class="place-item" onclick="selectPlace('${place.name}', '${place.address}')">
                        <div class="place-name">📍 ${place.name}</div>
                        <div class="place-address">${place.address}</div>
                    </div>
                `;
            });
            document.getElementById('search-results').innerHTML = html;
        }
        
        function selectPlace(name, address) {
            document.getElementById('end-input').value = address;
            showTab('nav-tab');
        }
    </script>
</body>
</html>''')
        
        @self.app.route('/api/plan_route', methods=['POST'])
        def api_plan_route():
            data = request.get_json()
            start = data.get('start')
            end = data.get('end')
            
            if not start or not end:
                return jsonify({"success": False, "message": "缺少参数"})
            
            result = self.route_planner.plan_route(start, end)
            
            if result:
                summary = self.route_planner.get_route_summary()
                summary["steps"] = result["steps"]
                return jsonify({"success": True, "data": summary})
            else:
                return jsonify({"success": False, "message": "路线规划失败"})
        
        @self.app.route('/api/start_navigation', methods=['POST'])
        def api_start_navigation():
            if not self.route_planner.current_route:
                return jsonify({"success": False, "message": "请先规划路线"})
            
            current_step = self.route_planner.current_step
            total_steps = len(self.route_planner.current_route["steps"])
            
            return jsonify({
                "success": True,
                "data": {
                    "current_step": current_step + 1,
                    "total_steps": total_steps,
                    "remaining_distance": self.route_planner.current_route["total_distance"]
                }
            })
        
        @self.app.route('/api/search_places', methods=['POST'])
        def api_search_places():
            data = request.get_json()
            keywords = data.get('keywords')
            city = data.get('city', '')
            
            if not keywords:
                return jsonify({"success": False, "message": "缺少关键词"})
            
            results = self.route_planner.search_places(keywords, city)
            
            if results:
                simplified_results = []
                for place in results:
                    simplified_results.append({
                        "name": place.get('name', ''),
                        "address": place.get('address', ''),
                        "location": place.get('location', '')
                    })
                return jsonify({"success": True, "data": simplified_results})
            else:
                return jsonify({"success": False, "message": "未找到结果"})
        
        @self.app.route('/api/get_current_step', methods=['GET'])
        def api_get_current_step():
            step = self.route_planner.get_current_step()
            
            if step:
                return jsonify({"success": True, "data": step})
            else:
                return jsonify({"success": False, "message": "没有当前步骤"})
        
        @self.app.route('/api/next_step', methods=['POST'])
        def api_next_step():
            step = self.route_planner.next_step()
            
            if step:
                return jsonify({"success": True, "data": step})
            else:
                return jsonify({"success": False, "message": "已到达终点"})
    
    def run(self):
        self.running = True
        print("[NAV] 启动导航服务...")
        print(f"[NAV] 访问地址: http://{self.host}:{self.port}")
        print("[NAV] 按 Ctrl+C 停止服务")
        self.app.run(host=self.host, port=self.port, debug=False)
    
    def start_background(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        time.sleep(1)
        print(f"[NAV] 导航服务已在后台启动: http://{self.host}:{self.port}")
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)