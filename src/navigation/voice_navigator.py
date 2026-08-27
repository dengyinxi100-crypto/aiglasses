"""
语音导航集成模块
ASR语音识别 → 千问信息提取 → RoutePlanner路线规划 → TTS语音反馈
实现"语音输入目的地 → 自动规划路线 → 语音播报导航"闭环
"""
import os
import asyncio
import threading
from .route_planner import RoutePlanner
from .map_api import MapAPI
from ..audio.asr_core import ASRCallback
from ..utils.tts_engine import tts_speak


class VoiceNavigator:
    """语音导航器 - ASR+RoutePlanner+TTS 联动"""

    def __init__(self, amap_api_key: str = None):
        self.amap_api_key = amap_api_key or os.getenv("AMAP_API_KEY", "")
        self.route_planner = RoutePlanner(self.amap_api_key) if self.amap_api_key else None
        self.map_api = MapAPI(self.amap_api_key) if self.amap_api_key else None
        self.asr = ASRCallback()
        self.last_command = ""
        self.listening = False
        self.navigating = False

    def start_listening(self):
        """开始监听语音指令"""
        self.listening = True
        if hasattr(self.asr, 'start'):
            self.asr.start()
        print("[VOICE_NAV] 开始监听语音指令...")

    def stop_listening(self):
        self.listening = False
        if hasattr(self.asr, 'stop'):
            self.asr.stop()

    def process_command(self, text: str) -> dict:
        """
        处理语音指令

        Returns:
            dict: {"action": "navigate"|"search"|"info"|"unknown",
                   "params": {...}, "response": "..."}
        """
        self.last_command = text
        text = text.strip()

        if not self.route_planner:
            return {"action": "error", "response": "路线规划服务未配置，请设置高德地图API密钥"}

        if "导航到" in text or "去" in text or "路线" in text:
            return self._handle_navigate(text)

        if "搜索" in text or "附近" in text or "找" in text:
            return self._handle_search(text)

        if "哪里" in text or "在哪" in text or "位置" in text:
            return self._handle_location(text)

        return {"action": "unknown", "response": f"未识别的指令: {text}"}

    def _handle_navigate(self, text: str) -> dict:
        destination = text
        for prefix in ["导航到", "去", "前往", "路线到", "怎么去"]:
            if prefix in text:
                destination = text.split(prefix, 1)[-1].strip()
                break

        start = "当前位置"
        if "从" in text and "到" in text:
            parts = text.split("到", 1)
            start_part = parts[0].replace("从", "").strip()
            destination = parts[1].strip()
            start = start_part

        if start == "当前位置":
            route_data = self.route_planner.plan_route("北京天安门", destination)
        else:
            route_data = self.route_planner.plan_route(start, destination)

        if not route_data:
            return {"action": "navigate", "params": {"destination": destination},
                    "response": f"无法规划到{destination}的路线，请检查地址是否正确"}

        summary = self.route_planner.get_route_summary()
        response = (
            f"已规划到{summary['end_address']}的路线，"
            f"全程约{summary['total_distance_km']}公里，"
            f"预计需要{summary['total_time_min']}分钟"
        )

        self.navigating = True
        return {"action": "navigate", "params": {"route": route_data, "summary": summary},
                "response": response}

    def _handle_search(self, text: str) -> dict:
        keyword = text
        for prefix in ["搜索", "找", "附近"]:
            if prefix in text:
                keyword = text.split(prefix, 1)[-1].strip()
                break

        if not self.map_api:
            return {"action": "search", "response": "地图服务未配置"}

        result = self.map_api.search_poi(keyword)
        if not result:
            return {"action": "search", "params": {"keyword": keyword},
                    "response": f"未找到与{keyword}相关的POI"}

        pois = result.get("pois", [])
        if not pois:
            return {"action": "search", "params": {"keyword": keyword},
                    "response": f"未找到{keyword}"}

        names = [p["name"] for p in pois[:3]]
        return {"action": "search", "params": {"keyword": keyword, "results": pois},
                "response": f"找到{len(pois)}个{keyword}相关结果: {', '.join(names)}"}

    def _handle_location(self, text: str) -> dict:
        keyword = text
        for prefix in ["哪里", "在哪", "位置"]:
            if prefix in text:
                keyword = text.split(prefix, 1)[-1].strip()
                break

        if not self.map_api:
            return {"action": "location", "response": "地图服务未配置"}

        loc = self.map_api.geocode(keyword)
        if not loc:
            return {"action": "location", "params": {"keyword": keyword},
                    "response": f"未找到{keyword}的位置"}

        return {"action": "location", "params": loc,
                "response": f"{keyword}位于{loc['province']}{loc['city']}{loc['district']}"}

    def get_next_step(self) -> str:
        """获取当前导航步骤的语音播报文本"""
        if not self.navigating or not self.route_planner:
            return ""

        step = self.route_planner.get_current_step()
        if not step:
            return ""

        return step.get("instruction", "")

    def advance_step(self) -> str:
        step = self.route_planner.next_step()
        if step:
            return step.get("instruction", "")
        return ""

    def speak_and_advance(self):
        instruction = self.get_next_step()
        if instruction:
            tts_speak(instruction)
            self.advance_step()

    def cleanup(self):
        self.stop_listening()
        self.navigating = False


_voice_nav_instance = None

def get_voice_navigator(amap_api_key: str = None) -> VoiceNavigator:
    global _voice_nav_instance
    if _voice_nav_instance is None:
        _voice_nav_instance = VoiceNavigator(amap_api_key)
    return _voice_nav_instance
